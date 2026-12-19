# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
"""Client side of the emulator test: AES-256-GCM-encrypted KV caches and queries for the trusted application,
plus plaintext copies for the normal-world comparison and reference arrays for checking the TA's output.

    python tee_emulator/make_payloads.py <rootfs>/root <refdir>
"""
import os, struct, sys
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

root, ref = sys.argv[1], sys.argv[2]
os.makedirs(root, exist_ok=True); os.makedirs(ref, exist_ok=True)
rng = np.random.default_rng(2026)
key = rng.bytes(32)                     # provisioned to the TA by CMD_SETKEY (no attestation or key exchange here)
open(os.path.join(root, "key.bin"), "wb").write(key); open(os.path.join(ref, "key.bin"), "wb").write(key)
g, d = AESGCM(key), 64
for L in [64, 128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]:
    r = rng if L in (64, 128, 256, 512, 1024, 2048, 4096, 8192) else np.random.default_rng(L)
    kv = r.standard_normal((L, 2, d)).astype(np.float32); q = r.standard_normal(d).astype(np.float32)
    n1, n2 = os.urandom(12), os.urandom(12)
    c1, c2 = g.encrypt(n1, kv.tobytes(), None), g.encrypt(n2, q.tobytes(), None)
    open(os.path.join(root, f"p_{L}.bin"), "wb").write(struct.pack("<II", L, d) + n1 + c1[-16:] + c1[:-16] + n2 + c2[-16:] + c2[:-16])
    open(os.path.join(root, f"plain_{L}.bin"), "wb").write(kv.tobytes() + q.tobytes())
    np.save(os.path.join(ref, f"ref_{L}.npy"), np.concatenate([kv.reshape(-1), q]))
