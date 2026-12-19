# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""PromptBench-Leak leaderboard: score a defence under the paper's attacker and rank it per channel.

A defence is a Python function that sanitises one prompt. It receives the record's tokens and returns the
sanitised tokens; it may also say whether inference state is isolated (memory channels closed) and whether
decoding is padded to a constant-time slot. The attacker sees the sanitised prompt through the six simulated
channels of the paper and knows which positions were changed and the value prior.

    python experiments/leaderboard.py                       # the paper's defences, ranked per channel
    python experiments/leaderboard.py --module my_defence   # add my_defence.sanitise(tokens, rng) -> tokens

The submission module must define
    NAME = "My defence"
    ISOLATED = True | False         # KV cache and activations kept out of normal-world memory
    CONST_SLOT = True | False       # decoding padded to a constant-time slot
    KIND = "substitution" | "redaction"
    def sanitise(tokens, rng): ...  # list[str] -> list[str] of the same length
For KIND = "substitution", a changed position discloses the cell of its replacement and the attacker treats the
replacement as a uniform draw from that cell. For KIND = "redaction", a changed position discloses nothing.

Writes outputs/tables/leaderboard.{csv,md,tex}. Results use the five seeds and 600 English test prompts per
seed of the paper, so the paper's defences reproduce Fig. 3 exactly.
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import csv
import importlib
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.report import save_table                                   # noqa: E402
from promptleak.simulation import ATTACKS, Defence                          # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
OUT_ATT, MEM_ATT = ["A-Sfx", "A-Inv", "A-Adapt"], ["A-KV", "A-Act"]


def paper_rows():
    """Per-attack means of the paper's defences from fig3_data_trf1.csv (written by run_all.py)."""
    with open(os.path.join(TAB, "fig3_data_trf1.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    # the six-attack mean is read from the table, not recomputed from the rounded per-attack values
    return {r[0]: {a: float(r[head.index(a)].split("±")[0]) for a in ATTACKS + ["Mean"]} for r in rows[1:]}


def score_module(modname):
    import experiments.revision as RV
    import experiments.run_all as RA
    from promptleak.config import DEFAULT, SIM
    from promptleak.runtime import evaluate_monitor
    m = importlib.import_module(modname)
    env, recs, _ = RA.build(False)
    en = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en"]
    mon = evaluate_monitor(seed=0, hp=DEFAULT)["detection"]
    original = env.sanitise

    def sanitise(rec, d, rng, eps):
        if d.name != m.NAME:
            return original(rec, d, rng, eps)
        ids = env.v.ids(rec["tokens"])
        new = m.sanitise(list(rec["tokens"]), rng)
        assert len(new) == len(ids), "sanitise must keep the number of tokens"
        x_t = ids.copy(); chan = []; mask = np.zeros(len(ids), dtype=bool)
        for i, (old, w) in enumerate(zip(rec["tokens"], new)):
            if w == old:
                chan.append(("id", None))
            elif m.KIND == "redaction":
                chan.append(("redact", None)); mask[i] = True
            else:
                if w in env.v.stoi and env.v.cell_of[env.v.stoi[w]] == env.v.cell_of[ids[i]]:
                    x_t[i] = env.v.stoi[w]
                else:     # a replacement outside the original's cell: score it as a uniform draw within the cell
                    cell = env.v.cells[env.v.cell_of[ids[i]]]; x_t[i] = cell[rng.integers(len(cell))]
                chan.append(("uniform", None)); mask[i] = True
        return ids, x_t, chan, mask, None

    env.sanitise = sanitise
    d = Defence(m.NAME, input_mech="redact" if m.KIND == "redaction" else "custom", tee="native" if m.ISOLATED else "none", const_slot=m.CONST_SLOT,
                encrypt_E=m.ISOLATED, rho=SIM.rho_overrun)
    r = RV.run(env, recs, [(m.NAME, d, DEFAULT.epsilon)], en, mon)
    return {a: float(np.mean(r[m.NAME][a])) for a in ATTACKS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=None, help="importable module defining NAME, ISOLATED, CONST_SLOT, sanitise")
    a = ap.parse_args()
    res = paper_rows()
    if a.module:
        sys.path.insert(0, os.getcwd())
        res[importlib.import_module(a.module).NAME + " (submitted)"] = score_module(a.module)
    mean = lambda r, atts: float(np.mean([r[x] for x in atts]))
    order = sorted(res, key=lambda k: mean(res[k], ATTACKS))
    rows = [[k, f"{mean(res[k], OUT_ATT):.1f}", f"{mean(res[k], MEM_ATT):.1f}", f"{res[k]['A-Tim']:.1f}",
             f"{res[k].get('Mean', mean(res[k], ATTACKS)):.1f}"] for k in order]
    save_table("leaderboard", ["Defence", "Output channel (A-Sfx, A-Inv, A-Adapt)", "Memory channel (A-KV, A-Act)",
                               "Timing (A-Tim)", "Six-attack mean"], rows, TAB,
               "PromptBench-Leak leaderboard: TRF1 (%) per channel under the paper's attacker; lower is better. "
               "Read the channel columns; the mean weights the attacks equally.")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
