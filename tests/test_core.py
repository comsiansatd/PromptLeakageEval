# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Fast checks of the core mechanisms (run: python tests/test_core.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from promptleak.privacy import fragment, schedule, substitute  # noqa: E402
from promptleak.secure import selftest                         # noqa: E402
from promptleak.vocab import Vocab                             # noqa: E402


def test_schedule_sums_to_eps():
    s = np.array([0.9, 0.5, 0.1, 0.8], dtype=np.float32); m = s > 0.35
    e = schedule(s, m, 1.5, 0.7)
    assert abs(e.sum() - 1.5) < 1e-9 and e[2] == 0 and e[1] > e[0]  # less sensitive -> more budget


def test_fragment_covers_sequence():
    s = np.random.default_rng(0).random(200).astype(np.float32)
    spans = fragment(s, 24, 0.5, 0.35)
    covered = [i for a, b in spans for i in range(a, b + 1)]
    assert covered == list(range(200))
    assert 10 <= np.mean([b - a + 1 for a, b in spans]) <= 40


def test_mechanism_is_eps_dp_within_cell():
    toks = [str(i) for i in range(300)] + [f"w{i}" for i in range(300)]
    v = Vocab(toks, cell_size=64)
    eps = 1.0
    for cid in range(3):
        members = v.cells[cid]
        P = np.stack([v.mech_probs(x, eps)[1] for x in members])
        ratio = np.max(P[:, None, :] / P[None, :, :])
        assert ratio <= np.exp(eps) + 1e-6, ratio  # Theorem 1 bound for any two cell members


def test_substitute_keeps_unflagged():
    toks = [f"w{i}" for i in range(100)]
    v = Vocab(toks, cell_size=16)
    ids = v.ids(toks[:10]); m = np.zeros(10, bool); m[3] = True
    out = substitute(ids, m, np.full(10, 0.5), v, np.random.default_rng(0))
    assert (out[~m] == ids[~m]).all() and v.cell_of[out[3]] == v.cell_of[ids[3]]


def test_crypto():
    assert selftest()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
