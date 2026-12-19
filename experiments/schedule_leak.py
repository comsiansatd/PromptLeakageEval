# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""How much does the sensitivity-weighted budget schedule (Eq. 4) reveal? (deterministic; a few minutes)

Writes outputs/tables/supp_schedule_leak:
  (a) From the surrogates alone. For every flagged token in the English test split, the total
      variation (TV) distance between the exponential-mechanism distribution at its scheduled
      budget eps_t and at the uniform budget eps / n_sens. TV bounds the advantage of any test
      that, from one surrogate, decides which of the two budgets was used.
  (b) From the schedule itself (worst case: the attacker is told eps_t, as in our threat model).
      The identifier type of each flagged token is predicted from its relative budget
      n_sens * eps_t / eps, binned into 20 quantile bins whose type frequencies are estimated on the
      attacker's own corpus. Accuracy and mutual information are compared with guessing the most
      frequent type.

    python experiments/schedule_leak.py
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.run_all as RA                       # noqa: E402
from promptleak.config import DEFAULT                  # noqa: E402
from promptleak.data.corpus import generate            # noqa: E402
from promptleak.privacy import schedule                # noqa: E402
from promptleak.report import save_table               # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
N_BINS = 20


def flagged(env, recs, eps):
    """(relative budget, eps_t, eps_uniform, token id, gold label) for every flagged token."""
    out = []
    for r in recs:
        mask, sigma = env.det.score(r["tokens"])  # not env.detect: its cache is keyed by record id
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        e_t = schedule(sigma, mask, eps, DEFAULT.t_sch)
        e_u = eps / len(idx)
        ids = env.v.ids(r["tokens"])
        for i in idx:
            out.append((e_t[i] / e_u, e_t[i], e_u, int(ids[i]), r["labels"][i]))
    return out


def tv(vocab, tok, e1, e2):
    _, p = vocab.mech_probs(tok, e1)
    _, q = vocab.mech_probs(tok, e2)
    return 0.5 * float(np.abs(p - q).sum())


def mutual_info(bins, labels):
    n = len(labels); joint = Counter(zip(bins, labels)); pb = Counter(bins); pl = Counter(labels)
    return sum(c / n * np.log2((c / n) / ((pb[b] / n) * (pl[l] / n))) for (b, l), c in joint.items())


def entropy(labels):
    n = len(labels)
    return -sum(c / n * np.log2(c / n) for c in Counter(labels).values())


def main():
    os.makedirs(TAB, exist_ok=True)
    env, recs, _ = RA.build(False)
    eps = DEFAULT.epsilon
    test = [r for r in recs if r["split"] == "test" and r["lang"] == "en"]
    attacker = [r for r in generate(4000, seed=31337) if r["lang"] == "en"]
    F_test, F_att = flagged(env, test, eps), flagged(env, attacker, eps)

    # (a) distinguishability from one surrogate
    d = np.array([tv(env.v, tok, et, eu) for _, et, eu, tok, _ in F_test])
    rel = np.array([f[0] for f in F_test])

    # (b) type from the schedule
    rel_att = np.array([f[0] for f in F_att])
    edges = np.unique(np.quantile(rel_att, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    b_att = np.searchsorted(edges, rel_att); b_test = np.searchsorted(edges, rel)
    lab_att = [f[4] for f in F_att]; lab_test = [f[4] for f in F_test]
    by_bin = {}
    for b, l in zip(b_att, lab_att):
        by_bin.setdefault(b, Counter())[l] += 1
    majority = Counter(lab_att).most_common(1)[0][0]
    pred = [by_bin[b].most_common(1)[0][0] if b in by_bin else majority for b in b_test]
    acc = 100 * np.mean([p == l for p, l in zip(pred, lab_test)])
    base = 100 * np.mean([majority == l for l in lab_test])
    mi, h = mutual_info(list(b_test), lab_test), entropy(lab_test)

    rows = [
        ["Flagged tokens (English test split)", f"{len(F_test)}"],
        ["Relative budget n_sens*eps_t/eps, median [5th, 95th percentile]",
         f"{np.median(rel):.2f} [{np.percentile(rel, 5):.2f}, {np.percentile(rel, 95):.2f}]"],
        ["(a) TV distance, scheduled vs uniform budget, median", f"{np.median(d):.4f}"],
        ["(a) TV distance, 95th percentile", f"{np.percentile(d, 95):.4f}"],
        ["(a) TV distance, maximum", f"{d.max():.4f}"],
        ["(b) Type accuracy from the schedule (%)", f"{acc:.1f}"],
        ["(b) Type accuracy, most frequent type (%)", f"{base:.1f}"],
        ["(b) Mutual information, schedule bin and type (bits)", f"{mi:.3f}"],
        ["(b) Entropy of the type (bits)", f"{h:.3f}"],
    ]
    save_table("supp_schedule_leak", ["Quantity", "Value"], rows, TAB,
               f"What the sensitivity-weighted schedule reveals, eps={eps}, T_sch={DEFAULT.t_sch}. "
               "(a) from one surrogate; (b) from the schedule itself, given to the attacker.")
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()
