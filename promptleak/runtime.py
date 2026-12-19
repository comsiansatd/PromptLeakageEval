# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Runtime layer and proxy inference engine.

* ``ProxyLM``: a small decoder-only transformer in NumPy with a KV cache. It is
  the inference workload for latency measurement on the host (weights are
  random; only cost matters). On a device, swap in the real model via
  ``promptleak.hf`` and the same timing harness.
* ``ConstantTimeSlot``: pads each decoding step to the slot Delta_t, calibrated
  as the p99 of natural per-token latency (Sec. 4.2.1).
* ``KLMonitor``: per-step KL(p_t || p_ref) with a windowed CUSUM test (Sec. 4.2.2),
  evaluated on a synthetic output-distribution model (benign / injected / drifted).
"""
import time

import numpy as np


# --------------------------------------------------------------------------- proxy LM
class ProxyLM:
    def __init__(self, d=512, layers=4, heads=8, vocab=8192, ff_mult=4, seed=0):
        rng = np.random.default_rng(seed)
        s = 1 / np.sqrt(d)
        self.d, self.L, self.h = d, layers, heads
        self.emb = (rng.standard_normal((vocab, d)) * s).astype(np.float32)
        self.Wqkv = [(rng.standard_normal((d, 3 * d)) * s).astype(np.float32) for _ in range(layers)]
        self.Wo = [(rng.standard_normal((d, d)) * s).astype(np.float32) for _ in range(layers)]
        self.W1 = [(rng.standard_normal((d, ff_mult * d)) * s).astype(np.float32) for _ in range(layers)]
        self.W2 = [(rng.standard_normal((ff_mult * d, d)) * s / 2).astype(np.float32) for _ in range(layers)]
        self.head = self.emb.T.copy()

    def embed(self, ids):
        return self.emb[np.asarray(ids) % self.emb.shape[0]]

    @staticmethod
    def _ln(x):
        return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)

    def _block(self, l, x, cache):
        n, d = x.shape
        hd = d // self.h
        qkv = self._ln(x) @ self.Wqkv[l]
        q, k, v = np.split(qkv, 3, axis=-1)
        if cache[l] is None:
            cache[l] = (k, v)
        else:
            cache[l] = (np.concatenate([cache[l][0], k]), np.concatenate([cache[l][1], v]))
        K, V = cache[l]
        q = q.reshape(n, self.h, hd).transpose(1, 0, 2)
        K = K.reshape(-1, self.h, hd).transpose(1, 0, 2)
        V = V.reshape(-1, self.h, hd).transpose(1, 0, 2)
        att = q @ K.transpose(0, 2, 1) / np.sqrt(hd)
        if n > 1:  # causal mask for prefill
            m = np.triu(np.ones((n, K.shape[1]), dtype=bool), k=K.shape[1] - n + 1)
            att = np.where(m, -1e9, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = (att @ V).transpose(1, 0, 2).reshape(n, d) @ self.Wo[l]
        x = x + o
        return x + np.maximum(self._ln(x) @ self.W1[l], 0) @ self.W2[l]

    def generate(self, E, n_out=64, step_hook=None):
        """E: (n, d) input embeddings. Returns (tokens, per-token natural latencies in ms)."""
        cache = [None] * self.L
        x = E.astype(np.float32)
        for l in range(self.L):
            x = self._block(l, x, cache)
        logits = x[-1] @ self.head
        out, lat = [], []
        for t in range(n_out):
            t0 = time.perf_counter()
            tok = int(np.argmax(logits))
            x = self.emb[tok][None]
            for l in range(self.L):
                x = self._block(l, x, cache)
            logits = x[-1] @ self.head
            nat = (time.perf_counter() - t0) * 1e3
            lat.append(nat)
            out.append(tok)
            if step_hook is not None:
                step_hook(t, nat)
        return out, np.array(lat)


# --------------------------------------------------------------------------- constant-time slot
class ConstantTimeSlot:
    def __init__(self, slot_ms):
        self.slot = slot_ms / 1e3
        self.overruns = 0
        self.steps = 0
        self._t0 = None

    def start(self):
        self._t0 = time.perf_counter()

    def release(self):
        """Busy-wait until the next multiple of the slot since start(); return padding (ms)."""
        el = time.perf_counter() - self._t0
        self.steps += 1
        k = max(1, int(np.ceil(el / self.slot)))
        if k > 1:
            self.overruns += 1
        target = self._t0 + k * self.slot
        pad = max(0.0, target - time.perf_counter())
        while time.perf_counter() < target:
            pass
        return pad * 1e3

    @staticmethod
    def calibrate(latencies_ms, pct=99.0):
        return float(np.percentile(latencies_ms, pct))


# --------------------------------------------------------------------------- KL monitor
def _kl(p, q):
    return float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))


class KLMonitor:
    def __init__(self, p_ref, tau0=0.12, ema=0.05, window=16, h=None):
        self.p_ref, self.tau, self.ema, self.W, self.h = p_ref, tau0, ema, window, h

    def run(self, dists):
        """Return True (ABORT) if the windowed CUSUM statistic exceeds h."""
        tau = self.tau
        S, hist = 0.0, []
        for p in dists:
            k = _kl(p, self.p_ref)
            hist.append(k - tau)
            if len(hist) > self.W:
                hist.pop(0)
            S = max(0.0, sum(hist))
            if S > self.h:
                return True
            tau = (1 - self.ema) * tau + self.ema * min(k, tau * 1.5)  # slow adaptation, capped
        return False


class OutputModel:
    """Synthetic per-step output distributions for benign, injected and drifted workloads."""

    def __init__(self, V=256, n_domains=6, seed=0):
        rng = np.random.default_rng(seed)
        self.V = V
        self.dom = rng.dirichlet(np.full(V, 0.3), size=n_domains + 2)  # last two: attacker, unseen
        self.rng = rng

    def sample(self, kind, steps=48, rng=None):
        rng = rng or self.rng
        if kind == "benign":
            base = self.dom[rng.integers(0, len(self.dom) - 2)]
        elif kind == "drift":  # benign but from a domain absent from calibration, blended
            base = 0.6 * self.dom[-1] + 0.4 * self.dom[rng.integers(0, len(self.dom) - 2)]
        else:                  # injected instruction / rapid probing
            w = rng.uniform(0.3, 0.7)
            base = (1 - w) * self.dom[rng.integers(0, len(self.dom) - 2)] + w * self.dom[-2]
        out = []
        for _ in range(steps):
            p = rng.dirichlet(base * 400 + 1e-3)
            out.append(p)
        return out


def evaluate_monitor(seed=0, n_cal=5000, n_eval=1000, target_fp=0.02, hp=None):
    """Calibrate the monitor on benign prompts and measure detection / false positives."""
    om = OutputModel(seed=seed)
    rng = np.random.default_rng(seed + 1)
    cal = [om.sample("benign", rng=rng) for _ in range(min(n_cal, 1500))]
    p_ref = np.mean([np.mean(c, 0) for c in cal], 0)
    tau0 = hp.kl_tau0 if hp else 0.12
    W = hp.monitor_window if hp else 16
    ema = hp.kl_ema if hp else 0.05

    def stat(dists):
        tau, hist, best = tau0, [], 0.0
        for p in dists:
            k = _kl(p, p_ref)
            hist.append(k - tau)
            if len(hist) > W:
                hist.pop(0)
            best = max(best, sum(hist))
            tau = (1 - ema) * tau + ema * min(k, tau * 1.5)
        return best
    cal_stats = np.array([stat(c) for c in cal])
    h = float(np.quantile(cal_stats, 1 - target_fp))
    mon = KLMonitor(p_ref, tau0, ema, W, h)
    ben = np.mean([mon.run(om.sample("benign", rng=rng)) for _ in range(n_eval)])
    inj = np.mean([mon.run(om.sample("inject", rng=rng)) for _ in range(n_eval)])
    # detection under workload drift: attacks issued while benign traffic has drifted, with the
    # reference still calibrated on the original workload -> monitor re-thresholded to keep FP fixed
    drift_cal = np.array([stat(om.sample("drift", rng=rng)) for _ in range(500)])
    h_drift = float(np.quantile(drift_cal, 1 - target_fp))
    mon_d = KLMonitor(p_ref, tau0, ema, W, h_drift)
    dri = np.mean([mon_d.run(om.sample("inject", rng=rng)) for _ in range(n_eval)])
    return {"threshold_h": h, "false_positive": float(ben), "detection": float(inj),
            "detection_drift": float(dri), "p_ref": p_ref}
