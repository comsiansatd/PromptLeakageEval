# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Wall-clock latency of every pipeline stage on the host (Table 7, Fig. 8).

All numbers are measured (time.perf_counter, CLOCK_MONOTONIC on Linux) after
warm-up. The inference workload is ``ProxyLM``; on a device, pass a real model
through ``promptleak.hf.HFRunner`` with the same harness.

Software AES (the Raspberry Pi 5 condition) is measured by re-running the
encryption micro-benchmark in a subprocess with AES-NI / PCLMUL disabled in
OpenSSL via OPENSSL_ia32cap.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

from .privacy import fragment, schedule, substitute
from .runtime import ConstantTimeSlot, ProxyLM
from .secure import Enclave, TrustedApp, attest_and_rotate, encrypt_embeddings, zeroise, TA_BINARY
import hashlib

AES_BENCH = r"""
import os, sys, time, json
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
k = AESGCM(os.urandom(32)); res = {}
for nbytes in map(int, sys.argv[1:]):
    buf = os.urandom(nbytes); ts = []
    for r in range(7):
        t = time.perf_counter(); k.encrypt(os.urandom(12), buf, b"aad"); ts.append((time.perf_counter() - t) * 1e3)
    res[nbytes] = sorted(ts)[1:-1]
print(json.dumps(res))
"""


def aes_times(nbytes_list, software=False):
    env = dict(os.environ)
    if software:
        # clear AES-NI (bit 57) and PCLMULQDQ (bit 33) in OpenSSL's capability vector
        env["OPENSSL_ia32cap"] = "~0x200000200000000"
    out = subprocess.run([sys.executable, "-c", AES_BENCH] + [str(b) for b in nbytes_list],
                         capture_output=True, text=True, env=env, check=True).stdout
    return {int(k): v for k, v in json.loads(out).items()}


def _prompt_of_length(records, n, rng):
    toks = []
    while len(toks) < n:
        toks += records[int(rng.integers(len(records)))]["tokens"]
    return toks[:n]


def measure(env, records, lengths=(32, 64, 128, 256, 512, 1024, 2048), runs=5, n_out=64,
            calib_prompts=20, kv_capacity=512, eps=1.5, seed=0, log=print):
    hp = env.hp
    rng = np.random.default_rng(seed)
    lm = ProxyLM()
    d = lm.d
    kv_bytes = 2 * lm.L * d * 4  # proxy KV bytes per token (fp32 K and V)
    ta = TrustedApp()
    k = attest_and_rotate(ta, ta.device_key.public_key(), hashlib.sha256(TA_BINARY).digest())

    # warm-up and slot calibration on short prompts (cooled device analogue)
    lat_cal = []
    for _ in range(calib_prompts):
        toks = _prompt_of_length(records, 128, rng)
        _, lat = lm.generate(lm.embed(env.v.ids(toks)), n_out=16)
        lat_cal.extend(lat[2:])
    slot = ConstantTimeSlot.calibrate(lat_cal, hp.slot_percentile)
    log(f"constant-time slot (p{hp.slot_percentile:.0f}) = {slot:.2f} ms")

    page_bytes = 16 * kv_bytes
    sw = aes_times([n * d * 4 for n in lengths] + [page_bytes], software=True)
    hw = aes_times([n * d * 4 for n in lengths] + [page_bytes], software=False)
    wide = aes_times([n * 4096 * 4 for n in lengths], software=False)
    wide_sw = aes_times([n * 4096 * 4 for n in lengths], software=True)

    rows = []
    for n in lengths:
        for r in range(runs):
            toks = _prompt_of_length(records, n, rng)
            ids = env.v.ids(toks)
            # ---- unprotected
            t0 = time.perf_counter()
            E0 = lm.embed(ids)
            _, nat = lm.generate(E0, n_out=n_out)
            t_unprot = (time.perf_counter() - t0) * 1e3
            # ---- Our pipeline stages
            t = time.perf_counter(); p_ner = env.det.p_ner(toks)
            from .detector import regex_flags
            sigma = hp.alpha * p_ner + hp.beta * regex_flags(toks); mask = sigma > hp.tau_sigma
            t_ner = (time.perf_counter() - t) * 1e3
            t = time.perf_counter(); spans = fragment(sigma, hp.l_frag, hp.lambda_co, hp.tau_sigma)
            t_frag = (time.perf_counter() - t) * 1e3
            t = time.perf_counter(); e_t = schedule(sigma, mask, eps, hp.t_sch)
            x_t = substitute(ids, mask, e_t, env.v, rng, spans)
            t_dp = (time.perf_counter() - t) * 1e3
            E = lm.embed(x_t)
            t = time.perf_counter(); iv, aad, ct = encrypt_embeddings(k, E); zeroise(E)
            t_enc = (time.perf_counter() - t) * 1e3
            # TEE side: decrypt + inference with slot padding + KL monitor + eviction
            from .secure import decrypt_embeddings
            t = time.perf_counter(); E2 = decrypt_embeddings(k, iv, aad, ct, (n, d)); t_dec = (time.perf_counter() - t) * 1e3
            enc = Enclave(k, kv_capacity_tokens=kv_capacity, kv_bytes_per_token=kv_bytes)
            t = time.perf_counter(); evicted = enc.run_kv(n, n_out, rng=rng); t_evict = (time.perf_counter() - t) * 1e3
            # monitor: KL over the full output vocabulary per step
            logits = rng.standard_normal((n_out, lm.head.shape[1])).astype(np.float32)
            pref = np.full(lm.head.shape[1], 1.0 / lm.head.shape[1], dtype=np.float32)
            t = time.perf_counter()
            for row in logits:
                p = np.exp(row - row.max()); p /= p.sum()
                float(np.sum(p * (np.log(p + 1e-12) - np.log(pref))))
            t_mon = (time.perf_counter() - t) * 1e3
            # constant-time padding: pad each natural step up to the slot (real busy-wait)
            ct_slot = ConstantTimeSlot(slot)
            pads = []
            for x in nat:
                ct_slot._t0 = time.perf_counter() - x / 1e3
                pads.append(ct_slot.release())
            t_pad = float(np.sum(pads))
            rows.append(dict(n=n, run=r, unprotected=t_unprot, ner=t_ner, frag=t_frag, dp=t_dp,
                             enc=t_enc + t_dec, pad=t_pad, monitor=t_mon, evict=t_evict,
                             enc_sw=float(np.mean(sw[n * d * 4])) * 2,
                             evict_sw=t_evict * float(np.mean(sw[page_bytes]) / max(np.mean(hw[page_bytes]), 1e-9)),
                             enc_hw_d4096=float(np.mean(wide[n * 4096 * 4])),
                             enc_sw_d4096=float(np.mean(wide_sw[n * 4096 * 4])),
                             overruns=ct_slot.overruns / max(ct_slot.steps, 1), slot_ms=slot, evicted=bool(evicted)))
        last = rows[-1]
        log(f"n={n:5d}  unprot={last['unprotected']:.0f} ms  enc={last['enc']:.2f}  enc_sw={last['enc_sw']:.2f}  evict={last['evict']:.1f}")
    return rows, slot
