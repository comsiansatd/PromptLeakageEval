# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Table writers (CSV / Markdown / LaTeX) and plotting helpers with a fixed, validated palette."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# categorical slots, fixed order (validated palette, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
AUTHOR = "Sheikh Tahir Bakhsh"
AFFIL = "Cardiff Metropolitan University"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.6, "figure.dpi": 110, "savefig.dpi": 220,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def fmt(m, h, nd=1):
    return f"{m:.{nd}f} ± {h:.{nd}f}"


def save_table(name, header, rows, outdir, caption=""):
    os.makedirs(outdir, exist_ok=True)
    import csv
    with open(os.path.join(outdir, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    with open(os.path.join(outdir, name + ".md"), "w", encoding="utf-8") as f:
        f.write((f"**{caption}**\n\n" if caption else "") + "\n".join(md) + "\n")
    esc = lambda s: str(s).replace("±", r"$\pm$").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", r"\hline",
           " & ".join(esc(h) for h in header) + r" \\", r"\hline"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


# In figures the evaluated pipeline is called "Our pipeline", as in the paper; "Our pipeline" is the code name.
DISPLAY = {"Our pipeline": "Our pipeline"}


def _display_names(fig):
    import matplotlib.text as mtext
    fig.canvas.draw()
    for ax in fig.axes:
        for axis, setter in ((ax.xaxis, ax.set_xticks), (ax.yaxis, ax.set_yticks)):
            labs = [t.get_text() for t in axis.get_ticklabels()]
            if any(a in l for l in labs for a in DISPLAY):
                for a, b in DISPLAY.items():
                    labs = [l.replace(a, b) for l in labs]
                setter(axis.get_ticklocs(), labs)
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        for a, b in DISPLAY.items():
            if a in s:
                s = s.replace(a, b)
        if s != t.get_text():
            t.set_text(s)


def savefig(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    _display_names(fig)
    fig.savefig(os.path.join(outdir, name + ".png"),
                metadata={"Author": AUTHOR, "Software": None, "Title": name})
    fig.savefig(os.path.join(outdir, name + ".pdf"),
                metadata={"Author": AUTHOR, "Creator": AFFIL, "Producer": AFFIL, "Title": name})
    plt.close(fig)


def end_label(ax, x, y, text, color=INK, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center",
                fontsize=8, color=INK)
