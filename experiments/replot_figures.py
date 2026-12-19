# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Redraw the paper's figures from saved results, without rerunning any experiment.

    python experiments/replot_figures.py

Reads outputs/logs/raw_results.pkl (Figs. 6 and 7; written by run_all.py and not kept in the repository), outputs/tables (Figs. 3, 4 and 5) and draws Fig. 1 directly.
Fig. 2 is drawn by draw_fig2_architecture.py and Fig. 8 by run_all.py --reuse-latency.
"""
import os
import pickle
import platform
import sys
from types import SimpleNamespace

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_all as RA                                              # noqa: E402
import figures_extra as FX                                        # noqa: E402
from promptleak.config import DEFAULT, SIM, SEEDS                 # noqa: E402
from promptleak.report import C, INK, INK2, plt, savefig          # noqa: E402
from promptleak.simulation import ATTACKS                         # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
FIG = os.path.join(ROOT, "outputs", "figures")


def fig5_lhs():
    import csv
    rows = list(csv.reader(open(os.path.join(TAB, "supp_lhs_sensitivity.csv"))))[1:]
    src = {}
    for outcome, param, val in rows:
        if param.startswith("R^2"):
            continue
        src.setdefault(outcome, []).append((param, float(val)))
    names = list(src)
    labs = [p for p, _ in src[names[0]]]
    order = np.argsort(np.abs([v for _, v in src[names[1]]]))
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    for ax, name, tag in zip(axs, names, ["(a) Our pipeline, six-attack mean", "(b) Our pipeline minus InferDPT-style"]):
        b = np.array([v for _, v in src[name]])
        ax.barh(range(len(b)), b[order], color=[C[0] if v >= 0 else C[1] for v in b[order]], height=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(b))); ax.set_yticklabels([labs[i] for i in order], fontsize=8)
        ax.set_xlabel("Standardised coefficient")
        ax.set_title(tag, loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    savefig(fig, "fig5_channel_sensitivity", FIG)


def main():
    RA.fig1()
    FX.fig3_heatmap()
    FX.fig4_strength()
    fig5_lhs()
    raw = pickle.load(open(os.path.join(ROOT, "outputs", "logs", "raw_results.pkl"), "rb"))
    seeds = SEEDS
    R5 = raw["table5"]
    names = sorted({k[0] for k in R5})
    t5 = {}
    for nm in names:
        for att in ATTACKS:
            t5[(nm, att)] = [RA.trf1_from(R5[(nm, s, DEFAULT.epsilon, SIM.adapt_T)], att) for s in seeds]
    cfgs = [SimpleNamespace(name="Our pipeline (native TEE model)"), SimpleNamespace(name="Output-noise")]
    RA.fig5(raw["fig5"], [1, 4, 16, 64, 256, 1024, 5000], seeds, DEFAULT, t5, cfgs)
    defs = [SimpleNamespace(name=n) for n in ["Our pipeline", "Output-noise", "InferDPT-style"]]
    RA.fig6_7(raw["sweep"], raw["sweep_utility"], defs, [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0], seeds[:3], DEFAULT,
              None, None, None, None, None)
    print("figures redrawn in", FIG)


if __name__ == "__main__":
    main()
