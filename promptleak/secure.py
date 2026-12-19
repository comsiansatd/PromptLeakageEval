# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Secure-execution layer: attestation, key agreement, encrypted transfer, enclave memory model.

Real cryptography (``cryptography`` / OpenSSL):
  * quote = SHA-256(TA binary) || X25519 session public key || verifier nonce,
    signed with ECDSA P-256 under a device key pinned by the rich-OS client
  * ECDH over Curve25519 -> HKDF-SHA256 -> per-session AES-256-GCM key k_t
  * E* = AES-GCM_{k_t}(E) with IV and AAD (session id, prompt counter)
  * evicted KV pages: page key = HKDF(k_t, "kv-page"), AAD binds page index and a
    monotonic eviction counter, so modified / replayed / rolled-back pages fail.

Simulated: the TrustZone isolation itself. ``Enclave`` is a software model of
the 64 MB secure heap that records which buffers would be readable from the
normal world (what an A_mem adversary can scrape) and the page access pattern.
On real hardware these parts are replaced by the OP-TEE trusted application.
"""
import hashlib
import os
import struct

import numpy as np
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

TA_BINARY = b"promptleak-ta-v1"  # stands in for the trusted-application image


def _raw(pub):
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _hkdf(secret, info, length=32):
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=info).derive(secret)


class TrustedApp:
    """Secure-world side (simulated)."""

    def __init__(self, device_key=None):
        self.device_key = device_key or ec.generate_private_key(ec.SECP256R1())
        self.measurement = hashlib.sha256(TA_BINARY).digest()

    def quote(self, nonce):
        self._sk = x25519.X25519PrivateKey.generate()
        body = self.measurement + _raw(self._sk.public_key()) + nonce
        sig = self.device_key.sign(body, ec.ECDSA(hashes.SHA256()))
        return body, sig

    def finish(self, client_pub_raw):
        shared = self._sk.exchange(x25519.X25519PublicKey.from_public_bytes(client_pub_raw))
        self.k = _hkdf(shared, b"promptleak-session")
        return self.k


def attest_and_rotate(ta, pinned_device_pub, expected_measurement):
    """Client side (Algorithm 1, lines 9-10). Returns session key or raises."""
    nonce = os.urandom(16)
    body, sig = ta.quote(nonce)
    pinned_device_pub.verify(sig, body, ec.ECDSA(hashes.SHA256()))  # raises InvalidSignature
    meas, ta_pub, n2 = body[:32], body[32:64], body[64:]
    if meas != expected_measurement or n2 != nonce:
        raise InvalidSignature("measurement or nonce mismatch")
    csk = x25519.X25519PrivateKey.generate()
    shared = csk.exchange(x25519.X25519PublicKey.from_public_bytes(ta_pub))
    k = _hkdf(shared, b"promptleak-session")
    k_ta = ta.finish(_raw(csk.public_key()))
    assert k == k_ta
    return k


def encrypt_embeddings(k, E, session_id=b"s0", counter=0):
    iv = os.urandom(12)
    aad = session_id + struct.pack(">Q", counter)
    ct = AESGCM(k).encrypt(iv, np.ascontiguousarray(E, dtype=np.float32).tobytes(), aad)
    return iv, aad, ct


def decrypt_embeddings(k, iv, aad, ct, shape):
    return np.frombuffer(AESGCM(k).decrypt(iv, ct, aad), dtype=np.float32).reshape(shape)


def zeroise(*arrays):
    """Best-effort overwrite of plaintext buffers (explicit_bzero analogue)."""
    for a in arrays:
        if isinstance(a, np.ndarray):
            a.fill(0)
        elif isinstance(a, bytearray):
            a[:] = b"\x00" * len(a)
        elif isinstance(a, list):
            for i in range(len(a)):
                a[i] = None


class Enclave:
    """Software model of the secure heap and KV-page eviction."""

    def __init__(self, k, heap_mb=64, kv_capacity_tokens=512, kv_bytes_per_token=131072,
                 page_tokens=16, native=True):
        self.k_page = _hkdf(k, b"kv-page")
        self.cap = kv_capacity_tokens
        self.kvb = kv_bytes_per_token
        self.page_tokens = page_tokens
        self.native = native
        self.counter = 0
        self.evicted = {}          # page index -> (counter, iv, ct) in normal-world memory
        self.access_log = []       # (step, page) reload events visible to the normal world

    # -- what A_mem can read from normal-world memory --------------------------------------
    def normal_world_view(self, n_tokens):
        if not self.native:        # emulated path: 'enclave' memory is ordinary user space
            return {"kv_plaintext": True, "evicted_pages": [], "access_log": []}
        pages = sorted(self.evicted)
        return {"kv_plaintext": False, "evicted_pages": pages, "access_log": list(self.access_log)}

    # -- page eviction with authenticated encryption ---------------------------------------
    def _aad(self, page, ctr):
        return struct.pack(">QQ", page, ctr)

    def evict(self, page, data: bytes):
        self.counter += 1
        iv = os.urandom(12)
        self.evicted[page] = (self.counter, iv, AESGCM(self.k_page).encrypt(iv, data, self._aad(page, self.counter)))

    def reload(self, page, step):
        ctr, iv, ct = self.evicted[page]
        self.access_log.append((step, page))
        return AESGCM(self.k_page).decrypt(iv, ct, self._aad(page, ctr))

    def run_kv(self, n_prompt, n_out, pages_per_step=2, rng=None):
        """Allocate KV for a prompt; evict overflow pages; touch some pages per step."""
        rng = rng or np.random.default_rng(0)
        n_pages = int(np.ceil((n_prompt + n_out) / self.page_tokens))
        cap_pages = self.cap // self.page_tokens
        page_bytes = self.page_tokens * self.kvb
        blob = os.urandom(page_bytes)  # contents irrelevant for cost; real data on device
        for p in range(cap_pages, n_pages):
            self.evict(p, blob)
        if n_pages > cap_pages:
            for s in range(n_out):
                for p in rng.choice(np.arange(cap_pages, n_pages), size=min(pages_per_step, n_pages - cap_pages), replace=False):
                    data = self.reload(int(p), s)
                    self.evict(int(p), data)
        return n_pages > cap_pages


def selftest():
    """Checks the cryptographic properties claimed in Sec. 5.1.3."""
    ta = TrustedApp()
    k = attest_and_rotate(ta, ta.device_key.public_key(), hashlib.sha256(TA_BINARY).digest())
    E = np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32)
    iv, aad, ct = encrypt_embeddings(k, E)
    assert np.allclose(decrypt_embeddings(k, iv, aad, ct, E.shape), E)
    # forged quote must fail
    bad = TrustedApp()
    try:
        attest_and_rotate(bad, ta.device_key.public_key(), hashlib.sha256(TA_BINARY).digest())
        raise AssertionError("forged quote accepted")
    except InvalidSignature:
        pass
    # replayed / rolled-back page must fail
    enc = Enclave(k)
    enc.evict(3, b"A" * 64)
    old = enc.evicted[3]
    enc.evict(3, b"B" * 64)
    ctr, iv2, ct2 = enc.evicted[3]
    enc.evicted[3] = (ctr, old[1], old[2])  # attacker swaps in the old ciphertext
    try:
        enc.reload(3, 0)
        raise AssertionError("rollback accepted")
    except InvalidTag:
        pass
    return True
