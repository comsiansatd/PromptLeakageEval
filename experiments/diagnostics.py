# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Diagnostics behind the paper's explanation of where leakage comes from.

Writes three tables to outputs/tables (deterministic; about one minute):
  table4_recall_by_type   detector recall per identifier type (all English test prompts)
  table4_cell_cardinality same-type values that share a cell with each value (attacker prior)
  supp_mechanism_flatness  how far Eq. 3 is from uniform sampling within a cell

    python experiments/diagnostics.py
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    # fix the OpenBLAS CPU kernel so that k-means cells, and hence every digit, match across x86 CPUs
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.config import DEFAULT                           # noqa: E402
from promptleak.data.corpus import generate                     # noqa: E402
from promptleak.detector import Detector                        # noqa: E402
from promptleak.report import save_table                        # noqa: E402
from promptleak.vocab import Vocab                              # noqa: E402
from experiments.run_all import utility_tasks                   # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")


def main():
    recs = generate(12000, seed=2026)
    attacker = generate(4000, seed=31337)
    det_train = [r for r in generate(6000, seed=99) if r["lang"] == "en" and r["template"].endswith("-0")]
    det = Detector(DEFAULT.alpha, DEFAULT.beta, DEFAULT.tau_sigma).fit(det_train)
    toks = [t for r in recs + attacker + det_train for t in r["tokens"]]
    toks += [t for u in utility_tasks(600) for t in u["tokens"]] + [str(i) for i in range(200)]
    v = Vocab(toks, d=DEFAULT.embed_dim, cell_size=DEFAULT.cell_size)

    # 1. detector recall per identifier type
    test = [r for r in recs if r["lang"] == "en" and r["split"] == "test"]
    hit, tot = Counter(), Counter()
    for r in test:
        m, _ = det.score(r["tokens"])
        for lab, flagged in zip(r["labels"], m):
            if lab != "O":
                tot[lab] += 1
                hit[lab] += int(flagged)
    rows = [[lab, tot[lab], f"{100 * hit[lab] / tot[lab]:.1f}"] for lab in sorted(tot, key=lambda k: hit[k] / tot[k])]
    rows.append(["All types", sum(tot.values()), f"{100 * sum(hit.values()) / sum(tot.values()):.1f}"])
    save_table("table4_recall_by_type", ["Identifier type", "gold tokens", "Recall (%)"], rows, TAB,
               f"Detector recall by identifier type, all {len(test)} English test prompts "
               f"(detector trained on {len(det_train)} prompts from an independent corpus).")

    # 2. same-type values sharing a cell
    vals = defaultdict(set)
    for r in attacker:
        for t, lab in zip(r["tokens"], r["labels"]):
            if lab != "O" and t in v.stoi:
                vals[lab].add(v.stoi[t])
    rows = []
    for lab, S in vals.items():
        per = np.array([sum(1 for m in v.cells[v.cell_of[x]] if int(m) in S) for x in S])
        rows.append([lab, len(S), f"{np.median(per):.1f}", f"{100 * np.mean(per <= 2):.0f}"])
    rows.sort(key=lambda r: (float(r[2]), r[1]))
    save_table("table4_cell_cardinality",
               ["Identifier type", "distinct values (attacker prior)", "median same-type values in the value's cell",
                "values whose cell holds <= 2 of the type (%)"], rows, TAB,
               f"Cell disclosure: how many values of the same identifier type share a cell (K_c = {DEFAULT.cell_size}).")

    # 3. flatness of the exponential mechanism
    rng = np.random.default_rng(0)
    ids = rng.choice(len(v.itos), 2000, replace=False)
    rows = []
    for e in (0.044, 0.214, 1.5, 8.0):
        ratio, tv = [], []
        for x in ids:
            _, p = v.mech_probs(int(x), e)
            if len(p) > 1:
                ratio.append(p.max() / p.min())
                tv.append(0.5 * np.abs(p - 1.0 / len(p)).sum())
        rows.append([e, f"{np.exp(e / 2):.3f}", f"{np.median(ratio):.3f}", f"{np.median(tv):.4f}"])
    save_table("supp_mechanism_flatness",
               ["eps_t", "bound exp(eps_t/2)", "median max/min probability ratio", "median TV distance from uniform"],
               rows, TAB, "Exponential mechanism (Eq. 3) versus uniform sampling within a cell, 2000 random tokens.")
    print("wrote table4_recall_by_type, table4_cell_cardinality, supp_mechanism_flatness")


if __name__ == "__main__":
    main()
