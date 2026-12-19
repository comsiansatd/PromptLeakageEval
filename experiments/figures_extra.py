# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Two figures drawn from saved result tables (no new experiments; a few seconds).

  fig3_leakage_heatmap     TRF1 per attack and defence, from outputs/tables/fig3_data_trf1.csv
  fig4_attacker_strength   six-attack mean TRF1 under three attacker strengths,
                           from outputs/tables/fig4_data_attacker_strength.csv

Run after experiments/run_all.py and experiments/revision.py:

    python experiments/figures_extra.py
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.report import C, INK, INK2, plt, savefig  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
FIG = os.path.join(ROOT, "outputs", "figures")

SHORT = {
    "Our pipeline (native TEE model)": "Our pipeline, native TEE",
    "Our pipeline (emulated, no isolation)": "Our pipeline, emulated",
    "Our pipeline (emulated, throttled)": "Our pipeline, throttled",
}
FOCAL = "Our pipeline, native TEE"


def read(name):
    with open(os.path.join(TAB, name + ".csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def mean_of(cell):
    return float(cell.split("±")[0])


def fig3_heatmap():
    head, rows = read("fig3_data_trf1")
    attacks = head[1:7]
    names = [SHORT.get(r[0], r[0]) for r in rows]
    M = np.array([[mean_of(c) for c in r[1:7]] for r in rows])
    mean = np.array([mean_of(r[7]) for r in rows])
    n = len(rows)
    first_sp = next(i for i, nm in enumerate(names) if nm.startswith("Our pipeline"))

    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    cmap = plt.get_cmap("Blues")
    xs = list(range(6)) + [6.6]                         # gap before the mean column
    data = np.column_stack([M, mean])
    for i in range(n):
        for j, x in enumerate(xs):
            v = data[i, j]
            ax.add_patch(plt.Rectangle((x - 0.5, i - 0.5), 1, 1, color=cmap(0.08 + 0.85 * v / 100), lw=0))
            ax.text(x, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 55 else INK,
                    fontweight="bold" if (j == 6 and names[i] == FOCAL) else "normal")
    ax.axhline(first_sp - 0.5, color="white", lw=3)
    ax.set_xlim(-0.5, 7.1); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(xs); ax.set_xticklabels(attacks + ["Mean"])
    ax.set_yticks(range(n)); ax.set_yticklabels(names)
    for t in ax.get_yticklabels():
        if t.get_text() == FOCAL:
            t.set_fontweight("bold")
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 25, 50, 75, 100])
    cb.set_label("TRF1 (%), lower = more private", fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=2)
    savefig(fig, "fig3_leakage_heatmap", FIG)


def fig4_strength():
    head, rows = read("fig4_data_attacker_strength")
    names = [SHORT.get(r[0], r[0]) for r in rows]
    W = np.array([mean_of(r[1]) for r in rows])
    D = np.array([mean_of(r[2]) for r in rows])
    S = np.array([mean_of(r[3]) for r in rows])
    order = np.argsort(D)                               # most private at the top

    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    ramp = ["#b9a8f5", "#6a4ce2", "#3a1f9e"]           # weaker, default, stronger: one purple scale
    for y, i in enumerate(order):
        if names[i] == FOCAL:
            ax.axhspan(y - 0.45, y + 0.45, color=C[0], alpha=0.12, lw=0, zorder=0)
        ax.plot([W[i], S[i]], [y, y], color="#b9a8f5", lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot(W[i], y, "o", ms=6, color=ramp[0], mec="white", mew=0.6, zorder=3)
        ax.plot(D[i], y, "o", ms=7, color=ramp[1], mec="white", mew=0.6, zorder=4)
        ax.plot(S[i], y, "^", ms=7, color=ramp[2], mec="white", mew=0.6, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[i] for i in order])
    for t in ax.get_yticklabels():
        t.set_color(INK)
        if t.get_text() == FOCAL:
            t.set_fontweight("bold"); t.set_color(C[0])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(10, 95)
    ax.set_xlabel("Six-attack mean TRF1 (%), lower = more private")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=ramp[0]),
               Line2D([], [], ls="", marker="o", ms=7, color=ramp[1]),
               Line2D([], [], ls="", marker="^", ms=7, color=ramp[2])]
    ax.legend(handles, ["Weaker attacker", "Default", "Stronger attacker"], loc="upper right",
              fontsize=8, handletextpad=0.2, borderaxespad=0.2)
    savefig(fig, "fig4_attacker_strength", FIG)


if __name__ == "__main__":
    fig3_heatmap()
    fig4_strength()
    print("wrote fig3_leakage_heatmap and fig4_attacker_strength to", FIG)
