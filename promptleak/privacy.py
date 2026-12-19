# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Privacy layer: fragmentation (Eq. 2), budget schedule (Eq. 4) and DP substitution (Eq. 3).

Fragmentation note: the Our pipeline design partitions a Universal Dependencies parse tree
into subtrees. Without a parser dependency, the default here partitions the
token sequence into contiguous spans (a UD subtree of a projective parse is a
contiguous span, so this is the projective special case) by greedy contraction
on Eq. 2 with a heap, O(n log n). ``fragment(..., spacy_nlp=nlp)`` restricts
merge boundaries to dependency-subtree boundaries when spaCy is installed.
"""
import heapq

import numpy as np


# --------------------------------------------------------------------------- Eq. 2
def fragment(sigma, l_frag=24, lambda_co=0.5, tau_sigma=0.35, boundaries=None):
    """Return a list of (start, end) spans covering 0..n-1.

    J = sum_k (|T_k| - L)^2 + lambda * #{(t,t'): sigma_t sigma_t' > tau, same fragment}
    Greedy contraction: repeatedly merge the adjacent pair with the most negative dJ.
    ``boundaries``: optional set of indices i where a merge between i-1 and i is forbidden.
    """
    n = len(sigma)
    if n == 0:
        return []
    # A pair (t,t') is co-sensitive if sigma_t*sigma_t' > tau. We count, per fragment, tokens with
    # sigma > sqrt(tau): any two of them form such a pair, so hi_A*hi_B counts cross pairs exactly
    # for these tokens (pairs mixing one high and one mid token are ignored).
    hi = sigma > np.sqrt(tau_sigma)
    start = list(range(n)); end = list(range(n)); size = [1] * n; high = [int(h) for h in hi]
    nxt = list(range(1, n)) + [-1]; prv = [-1] + list(range(n - 1)); alive = [True] * n
    ver = [0] * n
    L = l_frag

    def delta(a, b):
        s = size[a] + size[b]
        return (s - L) ** 2 - (size[a] - L) ** 2 - (size[b] - L) ** 2 + lambda_co * high[a] * high[b]

    heap = []
    for a in range(n - 1):
        if boundaries is None or (a + 1) not in boundaries:
            heapq.heappush(heap, (delta(a, a + 1), a, ver[a], a + 1, ver[a + 1]))
    while heap:
        d, a, va, b, vb = heapq.heappop(heap)
        if d >= 0:
            break
        if not (alive[a] and alive[b]) or ver[a] != va or ver[b] != vb:
            continue
        # merge b into a
        end[a] = end[b]; size[a] += size[b]; high[a] += high[b]
        alive[b] = False; ver[a] += 1
        nxt[a] = nxt[b]
        if nxt[a] != -1:
            prv[nxt[a]] = a
        for x, y in ((prv[a], a), (a, nxt[a])):
            if x != -1 and y != -1 and (boundaries is None or start[y] not in boundaries):
                heapq.heappush(heap, (delta(x, y), x, ver[x], y, ver[y]))
    return [(start[i], end[i]) for i in range(n) if alive[i]]


def spacy_boundaries(tokens, nlp):
    """Merge barriers between top-level dependency subtrees (optional, needs spaCy)."""
    from spacy.tokens import Doc
    doc = nlp(Doc(nlp.vocab, words=list(tokens)))
    b = set()
    for sent in doc.sents:
        for child in sent.root.children:
            lo = min(t.i for t in child.subtree)
            b.add(lo)
        b.add(sent.start)
    b.discard(0)
    return b


# --------------------------------------------------------------------------- Eq. 4
def schedule(sigma, mask, eps, t_sch=0.7, uniform=False):
    """Per-token budgets eps_t over flagged tokens; sum = eps."""
    e = np.zeros_like(sigma, dtype=np.float64)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return e
    if uniform:
        e[idx] = eps / len(idx)
    else:
        w = np.exp(-sigma[idx] / t_sch)
        e[idx] = eps * w / w.sum()
    return e


# --------------------------------------------------------------------------- Eq. 3
def substitute(tok_ids, mask, eps_t, vocab, rng, spans=None):
    """DP substitution of flagged tokens.

    Within a fragment, repeated mentions of the same token share one surrogate
    (drawn with the budget of the first mention); surrogates are redrawn across
    fragments. ``spans=None`` means one fragment (fragmentation disabled).
    Returns new token ids.
    """
    out = tok_ids.copy()
    if spans is None:
        spans = [(0, len(tok_ids) - 1)]
    for (a, b) in spans:
        shared = {}
        for t in range(a, b + 1):
            if not mask[t]:
                continue
            x = int(tok_ids[t])
            if x not in shared:
                members, p = vocab.mech_probs(x, eps_t[t])
                shared[x] = int(members[rng.choice(len(members), p=p)])
            out[t] = shared[x]
    return out
