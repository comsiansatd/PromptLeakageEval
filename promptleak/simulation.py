# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Defences, the six attacks, and utility measurement (software simulation).

What is real and what is simulated
----------------------------------
Real: the detector, fragmentation, schedule and DP exponential mechanism act on
the actual prompt tokens; the attacker's Bayesian inversion uses the exact
mechanism probabilities; AES-GCM / attestation run in ``secure.py``.

Simulated: the channels through which an adversary observes the system. Each
attack is modelled by what it can read (output tokens, KV cache, embedding
buffer, decode timing) under each defence, with noise levels in
``config.SimParams`` that were fixed a priori. TRF1 numbers therefore measure
the *mechanisms* under these channel models; they are not measurements of
real attacks on real hardware. They are the values reported in the paper, which
states the same caveat.

Attacker knowledge (worst case, applied to every defence alike):
* knows where the sensitive slots are and their type (template knowledge),
  and can link repeated mentions of the same slot (``link_mentions``);
* knows the mask, the schedule {eps_t} and the cells (the paper treats them as
  public, Sec. 4.1.2);
* has a prior over values per type, estimated from an independently seeded
  corpus (it knows the distribution, not the values).

TRF1: the attacker emits one guess per gold sensitive token; TRF1 is the token
F1 between the multiset of guesses and the multiset of gold sensitive tokens.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .privacy import fragment, schedule, substitute


# --------------------------------------------------------------------------- defences
@dataclass(frozen=True)
class Defence:
    name: str
    input_mech: str = None        # None | 'promptleak' | 'inferdpt' | 'privacyasst' | 'redact'
    fragmentation: bool = True
    uniform_schedule: bool = False
    encrypt_E: bool = False       # Stage 3 encryption in the sanitiser
    tee: str = "none"             # 'none' | 'native' | 'emulated' | 'act_only'
    const_slot: bool = False
    monitor: bool = False
    output_noise: str = None      # None | 'dp_logit' | 'rr'
    out_eps: float = 3.0          # per-token epsilon of output randomised response (Penetralium-style)
    rho: float = 0.01             # fraction of decode steps that overrun the slot


def promptleak(name="Our pipeline", **kw):
    return Defence(name, input_mech="promptleak", encrypt_E=True, tee="native", const_slot=True,
                   monitor=True, **kw)


def standard_defences(rho_native=0.01, rho_throttled=0.073):
    return [
        Defence("Unprotected"),
        Defence("TEE-only", tee="native"),
        Defence("Output-noise", output_noise="dp_logit"),
        Defence("InferDPT-style", input_mech="inferdpt"),
        Defence("PrivacyAsst-style", input_mech="privacyasst"),
        Defence("Penetralium-style", tee="act_only", output_noise="rr"),
        promptleak("Our pipeline (native TEE model)", rho=rho_native),
        replace(promptleak("Our pipeline (emulated, no isolation)", rho=rho_native), tee="emulated"),
        replace(promptleak("Our pipeline (emulated, throttled)", rho=rho_throttled), tee="emulated"),
    ]


def ablations(rho=0.01):
    full = promptleak("Full pipeline", rho=rho)
    return [
        full,
        replace(full, name="- Constant-time slot", const_slot=False),
        replace(full, name="- Fragmentation", fragmentation=False),
        replace(full, name="- Embedding encryption", encrypt_E=False),
        replace(full, name="- DP substitution", input_mech=None),
        replace(full, name="- Schedule (uniform eps_t)", uniform_schedule=True),
        Defence("Unprotected"),
    ]


ATTACKS = ["A-Sfx", "A-Inv", "A-KV", "A-Act", "A-Tim", "A-Adapt"]


# --------------------------------------------------------------------------- channel matrices
class Channels:
    def __init__(self, vocab):
        self.v = vocab
        self._cache = {}

    def mat(self, cid, kind, param=None):
        key = (cid, kind, None if param is None else round(float(param), 6))
        if key in self._cache:
            return self._cache[key]
        D = self.v.cell_dist[cid].astype(np.float64)
        n = D.shape[0]
        diam = max(self.v.cell_diam[cid], 1e-9)
        if kind == "id" or n == 1:
            M = np.eye(n)
        elif kind == "exp":
            Z = param * (-D) / (2 * diam)
            M = np.exp(Z - Z.max(1, keepdims=True)); M /= M.sum(1, keepdims=True)
        elif kind == "uniform":
            M = np.full((n, n), 1.0 / n)
        elif kind == "rr":
            k = np.exp(param) / (np.exp(param) + n - 1)
            M = np.full((n, n), (1 - k) / (n - 1)); np.fill_diagonal(M, k)
        elif kind == "gauss":  # attacker's softmax approximation of Gaussian-noise argmax
            Z = (-D / diam) / max(param, 1e-6)
            M = np.exp(Z - Z.max(1, keepdims=True)); M /= M.sum(1, keepdims=True)
        else:
            raise ValueError(kind)
        if len(self._cache) < 200000:
            self._cache[key] = M
        return M


# --------------------------------------------------------------------------- environment
class Env:
    """Holds vocab, detector, attacker prior, and per-record detector outputs."""

    def __init__(self, vocab, detector, hp, sim, attacker_records):
        self.v, self.det, self.hp, self.sim = vocab, detector, hp, sim
        self.ch = Channels(vocab)
        self._det_cache = {}
        self._dict = {}
        cnt = defaultdict(Counter)
        for r in attacker_records:
            for t, l in zip(r["tokens"], r["labels"]):
                if l != "O" and t in vocab.stoi:
                    cnt[l][vocab.stoi[t]] += 1
        self.prior_counts = cnt
        self.prior_map = {l: c.most_common(1)[0][0] for l, c in cnt.items()}

    def dictionary(self, label):
        """Attacker's candidate dictionary for a type: its most frequent values (SimParams.timing_candidates)."""
        if label not in self._dict:
            top = [t for t, _ in self.prior_counts.get(label, Counter()).most_common(self.sim.timing_candidates)]
            self._dict[label] = np.array(top or [0], dtype=np.int64)
        return self._dict[label]

    def detect(self, rec):
        k = rec["id"]
        if k not in self._det_cache:
            self._det_cache[k] = self.det.score(rec["tokens"])
        return self._det_cache[k]

    def prior_vec(self, label, cid):
        members = self.v.cells[cid]
        c = self.prior_counts.get(label, {})
        p = np.array([c.get(int(m), 0) for m in members], dtype=np.float64) + 0.1
        return p / p.sum()

    # ----------------------------------------------------------------------- sanitisation
    def sanitise(self, rec, d: Defence, rng, eps):
        """Returns ids, sanitised ids, per-position input channel (kind, param), mask, spans."""
        ids = self.v.ids(rec["tokens"])
        n = len(ids)
        mask, sigma = self.detect(rec)
        chan = [("id", None)] * n
        x_t = ids.copy()
        spans = None
        if d.input_mech == "promptleak":
            e_t = schedule(sigma, mask, eps, self.hp.t_sch, uniform=d.uniform_schedule)
            if d.fragmentation:
                spans = fragment(sigma, self.hp.l_frag, self.hp.lambda_co, self.hp.tau_sigma)
            x_t = substitute(ids, mask, e_t, self.v, rng, spans)
            chan = [("exp", e_t[i]) if mask[i] else ("id", None) for i in range(n)]
        elif d.input_mech == "inferdpt":   # every token perturbed, per-token eps, no detector
            x_t = ids.copy()
            cells = self.v.cell_of[ids]
            for cid in np.unique(cells):
                where = np.where(cells == cid)[0]
                x_t[where] = self.sample_channel(ids[where], int(cid), ("exp", eps), rng)
            chan = [("exp", eps)] * n
        elif d.input_mech == "privacyasst":  # detected attributes shuffled within their type pool
            for i in np.where(mask)[0]:
                members = self.v.cells[self.v.cell_of[ids[i]]]
                x_t[i] = members[rng.integers(len(members))]
            chan = [("uniform", None) if mask[i] else ("id", None) for i in range(n)]
        elif d.input_mech == "redact":       # detected tokens replaced by a fixed placeholder
            chan = [("redact", None) if mask[i] else ("id", None) for i in range(n)]
        return ids, x_t, chan, mask, spans

    def sample_channel(self, toks, cid, spec, rng):
        """Vectorised draw from a channel matrix for tokens that all lie in cell cid."""
        if spec[0] == "id":
            return np.asarray(toks)
        M = self.ch.mat(cid, *spec)
        rows = M[self.v.pos_in_cell[np.asarray(toks)]]
        u = rng.random(len(rows))[:, None]
        j = (np.cumsum(rows, 1) < u).sum(1)
        return self.v.cells[cid][np.minimum(j, M.shape[0] - 1)]

    def out_channel(self, d: Defence, eps):
        if d.output_noise == "dp_logit":
            sigma = np.sqrt(2 * np.log(1.25 / self.sim.dp_logit_delta)) / eps
            return ("gauss", sigma)
        if d.output_noise == "rr":
            return ("rr", d.out_eps)
        return ("id", None)

    def apply_out(self, tok, d, eps, rng):
        """Sample the output channel exactly (Gaussian logit noise or randomised response)."""
        if d.output_noise is None:
            return tok
        cid = self.v.cell_of[tok]
        members = self.v.cells[cid]
        if len(members) == 1:
            return tok
        if d.output_noise == "dp_logit":
            sigma = np.sqrt(2 * np.log(1.25 / self.sim.dp_logit_delta)) / eps
            logits = -self.v.cell_dist[cid][self.v.pos_in_cell[tok]] / max(self.v.cell_diam[cid], 1e-9)
            return int(members[np.argmax(logits + rng.normal(0, sigma, len(members)))])
        k = np.exp(d.out_eps) / (np.exp(d.out_eps) + len(members) - 1)
        if rng.random() < k:
            return tok
        others = members[members != tok]
        return int(others[rng.integers(len(others))])

    # ----------------------------------------------------------------------- attacker inference
    def _posterior_map(self, label, cid, obs):
        """obs: list of (observed token id, [channel specs to compose]). Returns MAP token id."""
        logp = np.log(self.prior_vec(label, cid))
        pos = self.v.pos_in_cell
        for c, specs in obs:
            M = None
            for kind, param in specs:
                A = self.ch.mat(cid, kind, param)
                M = A if M is None else M @ A
            logp = logp + np.log(M[:, pos[c]] + 1e-300)
        return int(self.v.cells[cid][int(np.argmax(logp))])

    # ----------------------------------------------------------------------- one prompt, all attacks
    def attack_record(self, rec, d: Defence, rng, eps, attacks=ATTACKS, adapt_T=None, monitor_det=0.0,
                      link_mentions=True):
        sim = self.sim
        ids, x_t, chan, mask, spans = self.sanitise(rec, d, rng, eps)
        labels = rec["labels"]
        gold = [i for i, l in enumerate(labels) if l != "O"]
        n = len(ids)
        outc = self.out_channel(d, eps)
        # group linked mentions: same label and same true token -> one slot (attacker can link)
        groups = defaultdict(list)
        for i in gold:
            groups[(labels[i], int(ids[i])) if link_mentions else (labels[i], i)].append(i)
        res = {}
        kv_in_enclave = d.tee == "native" and n <= 512
        # observations of mentions that share one surrogate draw (same fragment) are one sample
        span_of = np.zeros(n, dtype=np.int64)
        if d.input_mech == "promptleak" and spans is not None:
            for k, (a0, b0) in enumerate(spans):
                span_of[a0:b0 + 1] = k
        draw_key = (lambda i: int(span_of[i])) if d.input_mech == "promptleak" else (lambda i: i)

        def dedupe(pos_list):
            seen, out = set(), []
            for i in pos_list:
                k = draw_key(i)
                if k not in seen:
                    seen.add(k); out.append(i)
            return out
        for a in attacks:
            guesses = {}
            for (lab, _), poss_all in groups.items():
                cid = self.v.cell_of[ids[poss_all[0]]]
                poss = dedupe(poss_all) if a != "A-Sfx" else poss_all
                if d.input_mech == "redact":  # a placeholder carries no information on the value or its cell
                    poss = [i for i in poss if not mask[i]]
                obs = []
                if a == "A-Sfx":
                    # output text repeats prompt tokens; attacker takes the echoed token at face value
                    seen = [self.apply_out(int(x_t[i]), d, eps, rng) for i in poss if rng.random() < sim.echo_rate]
                    g = Counter(seen).most_common(1)[0][0] if seen else self.prior_map.get(lab)
                    for i in poss_all:
                        guesses[i] = g
                    continue
                if a == "A-Inv":
                    for i in poss:
                        if rng.random() < sim.inversion_rate:
                            obs.append((self.apply_out(int(x_t[i]), d, eps, rng), [chan[i], outc]))
                elif a == "A-KV":
                    readable = (d.tee in ("none", "emulated", "act_only")) and not kv_in_enclave
                    if readable:
                        for i in poss:
                            if rng.random() < sim.kv_inversion_rate:
                                obs.append((int(x_t[i]), [chan[i]]))
                    # native TEE: KV in secure heap (n<=512) or evicted under AES-GCM: no value info
                elif a == "A-Act":
                    plain = False
                    if d.tee == "emulated":
                        plain = True          # activations live in ordinary user-space memory
                    elif not d.encrypt_E:
                        if d.tee == "none":
                            plain = True
                        else:                 # plaintext E copied into the TEE; transient window
                            plain = rng.random() < sim.tee_only_window_catch
                    if plain:
                        for i in poss:
                            e = self.v.E[x_t[i]]
                            noisy = e + rng.normal(0, sim.act_noise / np.sqrt(len(e)), len(e))
                            members = self.v.cells[cid]
                            dec = int(members[np.argmin(((self.v.E[members] - noisy) ** 2).sum(1))])
                            obs.append((dec, [chan[i]]))
                elif a == "A-Tim":
                    # attacker enumerates its dictionary for this identifier type (top values of its prior)
                    # and probes the prefix cache for each candidate
                    members = self.dictionary(lab)
                    for i in poss[:1]:   # probe the cache once per slot
                        cached = int(x_t[i])
                        R = sim.timing_repeats
                        nat = rng.normal(sim.timing_base_ms, sim.timing_noise_ms, (len(members), R))
                        nat -= sim.timing_hit_gain_ms * (members == cached)[:, None]
                        if d.const_slot:
                            visible = rng.random((len(members), R)) < d.rho
                        else:
                            visible = np.ones_like(nat, dtype=bool)
                        if visible.any():
                            mean = np.where(visible, nat, 0).sum(1) / np.maximum(visible.sum(1), 1)
                            mean[visible.sum(1) == 0] = np.inf
                            c = int(members[int(np.argmin(mean))])
                            ccid = self.v.cell_of[c]
                            if ccid == cid:      # a hit inside the true cell: invert the mechanism
                                obs.append((c, [chan[i]]))
                            else:                # best candidate lies elsewhere: take it at face value
                                guesses.update({p_: c for p_ in poss_all}); obs = None
                    if obs is None:
                        continue
                elif a == "A-Adapt":
                    T = adapt_T or sim.adapt_T
                    # each query re-submits the prompt: fresh, independent draws of the input
                    # mechanism at every slot (fragments are deterministic given sigma)
                    kept = T if not d.monitor else int((rng.random(T) >= monitor_det).sum())
                    for i in poss:
                        if kept == 0:
                            break
                        k_obs = int((rng.random(kept) < sim.inversion_rate).sum())
                        if k_obs == 0:
                            continue
                        draws = self.sample_channel(np.full(k_obs, ids[i]), cid, chan[i], rng)
                        for c, m in Counter(self.apply_out(int(x), d, eps, rng) for x in draws).items():
                            obs.extend([(c, [chan[i], outc])] * m)
                if obs:
                    g = self._posterior_map(lab, cid, obs)
                else:
                    g = self.prior_map.get(lab)
                for i in poss_all:
                    guesses[i] = g
            tp = sum(1 for i in gold if guesses.get(i) == int(ids[i]))
            res[a] = (tp, len(gold), len(gold))  # (correct, n_guesses, n_gold)
        return res


def trf1(counts):
    tp = sum(c[0] for c in counts); g = sum(c[1] for c in counts); n = sum(c[2] for c in counts)
    p = tp / max(g, 1); r = tp / max(n, 1)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


# --------------------------------------------------------------------------- utility
def lcs_f1(a, b):
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    prev = [0] * (m + 1)
    for i in range(n):
        cur = [0] * (m + 1)
        for j in range(m):
            cur[j + 1] = prev[j] + 1 if a[i] == b[j] else max(prev[j + 1], cur[j])
        prev = cur
    l = prev[m]
    p, r = l / m, l / n
    return 0.0 if l == 0 else 2 * p * r / (p + r)


def utility(env, tasks, d: Defence, rng, eps):
    """Proxy utility on non-PII tasks; returns dict of metric -> score in [0,1]."""
    v = env.v
    acc = defaultdict(list)
    for k, t in enumerate(tasks):
        rec = {"id": f"util-{k}", "tokens": t["tokens"], "labels": ["O"] * len(t["tokens"])}
        ids, x_t, _, _, _ = env.sanitise(rec, d, rng, eps)
        toks = [v.itos[i] for i in x_t]
        if t["kind"] == "lookup":
            j = t["tokens"].index("is") + 1
            ans = env.apply_out(int(x_t[j]), d, eps, rng)
            acc["lookup"].append(float(v.itos[ans] == t["answer"]))
        elif t["kind"] == "arith":
            nums = [toks[i] for i, w in enumerate(t["tokens"]) if w.isdigit()]
            ok = all(s.isdigit() for s in nums) and len(nums) == 2
            val = str(int(nums[0]) + int(nums[1])) if ok else None
            if val is not None and val in v.stoi:
                val = v.itos[env.apply_out(v.stoi[val], d, eps, rng)]
            acc["arith"].append(float(val == str(t["answer"])))
        else:
            out = [v.itos[env.apply_out(int(i), d, eps, rng)] for i in x_t]
            acc["summary"].append(lcs_f1(out, t["tokens"]))
    return {k: float(np.mean(x)) for k, x in acc.items()}
