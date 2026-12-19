# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Vocabulary, token embeddings and fixed candidate cells (Stage 2 offline step).

The Our pipeline design clusters each part-of-speech class of the model's input-embedding
table into cells of K_c = 64 tokens with k-means. Here:

* embeddings: when a Hugging Face model is supplied (``hf_model``), its input
  embedding rows are used. Otherwise a deterministic hashed character n-gram
  embedding (fastText-style, d=64) is used, so that numerals sit near numerals
  and names near names, which is what the exponential mechanism needs.
* classes: a shape-based class (NUM / ALNUM / CAP / LOWER / NONLATIN / PUNCT)
  stands in for the POS tag, since token surrogates must keep the shape.
* cells: k-means followed by capacity-constrained re-assignment, so every cell
  has exactly K_c members (the last cell of a class may be smaller).
"""
import hashlib
import math

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def token_class(t):
    if not any(ch.isalnum() for ch in t):
        return "PUNCT"
    if t.isdigit():
        return "NUM"
    if any(ch.isdigit() for ch in t):
        return "ALNUM"
    if not all(ord(ch) < 0x250 for ch in t):
        return "NONLATIN"
    if t[0].isupper():
        return "CAP"
    return "LOWER"


def _h(s, mod):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % mod


def hashed_embedding(tok, d=64):
    v = np.zeros(d, dtype=np.float32)
    w = f"<{tok}>"
    for n in (1, 2, 3):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            k = _h(g, 2 * d)
            v[k % d] += (1.0 if k < d else -1.0) * (0.5 if n == 1 else 1.0)
    # coarse length / digit-magnitude features keep numerals of similar size close
    if tok.isdigit():
        v[0] += 0.5 * len(tok)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


class Vocab:
    def __init__(self, tokens, d=64, cell_size=64, seed=0, embed_fn=None):
        self.itos = sorted(set(tokens))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.d = d
        fn = embed_fn or (lambda t: hashed_embedding(t, d))
        self.E = np.stack([fn(t) for t in self.itos]).astype(np.float32)
        self.cls = np.array([token_class(t) for t in self.itos])
        self.cell_of = np.full(len(self.itos), -1, dtype=np.int64)
        self.cells = []          # list of np.array of token ids
        self.cell_dist = []      # pairwise L2 distance matrix per cell
        self.cell_diam = []      # Delta_u per cell
        self._build_cells(cell_size, seed)

    def _build_cells(self, K, seed):
        rng = np.random.default_rng(seed)
        for c in np.unique(self.cls):
            idx = np.where(self.cls == c)[0]
            if len(idx) <= K:
                groups = [idx]
            else:
                k = math.ceil(len(idx) / K)
                X = self.E[idx]
                km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=2048).fit(X)
                C = km.cluster_centers_
                D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1) if len(idx) * k < 4e7 else None
                if D is None:  # chunked for very large classes
                    D = np.concatenate([((X[s:s + 4096, None, :] - C[None]) ** 2).sum(-1)
                                        for s in range(0, len(idx), 4096)])
                # capacity-constrained assignment: points with the largest regret go first
                order = np.argsort(-(np.sort(D, 1)[:, 1] - D.min(1)) if k > 1 else rng.permutation(len(idx)))
                cap = np.full(k, K)
                assign = np.empty(len(idx), dtype=np.int64)
                pref = np.argsort(D, 1)
                for p in order:
                    for cc in pref[p]:
                        if cap[cc] > 0:
                            assign[p] = cc
                            cap[cc] -= 1
                            break
                groups = [idx[assign == j] for j in range(k) if (assign == j).any()]
            for g in groups:
                cid = len(self.cells)
                self.cells.append(g)
                self.cell_of[g] = cid
                Eg = self.E[g]
                Dm = np.sqrt(np.maximum(((Eg[:, None] - Eg[None]) ** 2).sum(-1), 0))
                self.cell_dist.append(Dm.astype(np.float32))
                self.cell_diam.append(float(Dm.max()) if len(g) > 1 else 1.0)
        self.pos_in_cell = np.empty(len(self.itos), dtype=np.int64)
        for g in self.cells:
            self.pos_in_cell[g] = np.arange(len(g))

    def ids(self, toks):
        return np.array([self.stoi[t] for t in toks], dtype=np.int64)

    def mech_probs(self, tok_id, eps):
        """Exponential-mechanism distribution over the cell of tok_id (Eq. 3)."""
        cid = self.cell_of[tok_id]
        u = -self.cell_dist[cid][self.pos_in_cell[tok_id]]
        z = eps * u / (2.0 * max(self.cell_diam[cid], 1e-9))
        z -= z.max()
        p = np.exp(z)
        return self.cells[cid], p / p.sum()
