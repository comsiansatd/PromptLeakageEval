# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Which differences in Table 8 are significant: paired bootstrap over prompts (10,000 resamples),
95% percentile CIs, two-sided p, and Holm correction across the contrasts of each model. Redaction is restored with tolerant placeholder matching.

    python experiments/real_significance.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.report import save_table          # noqa: E402

OUT = os.path.join(ROOT, "outputs", "real_llm")
N_BOOT = 10_000
TYPED = {"Qwen2.5-0.5B": "qa_typed_q0.5B_p200_w600.jsonl", "Qwen2.5-1.5B": "qa_typed_q1.5B_p100_w600.jsonl",
         "Qwen2.5-7B": "qa_typed_q7B_n500_p500_w600.jsonl",
         "Mistral-7B": "qa_typed_mistral7B_n500_p500_w600.jsonl"}
RUNS = {  # model: (leakage progress file, QA progress file)
    "Qwen2.5-0.5B": ("leak_p100_w600.jsonl", "qa_p200_w600.jsonl"),
    "Qwen2.5-1.5B": ("leak_q1.5B_run1_p50_w600.jsonl", "qa_q1.5B_run1_p100_w600.jsonl"),
    # 7B models: second round, 500 leakage and 500 QA prompts
    "Qwen2.5-7B": ("leak_q7B_n500_p500_w600.jsonl", "qa_q7B_n500_p500_w600.jsonl"),
    "Mistral-7B": ("leak_mistral7B_n500_p500_w600.jsonl", "qa_mistral7B_n500_p500_w600.jsonl"),
}
SP, IDPT, RED = "Our pipeline substitution", "InferDPT-style", "Redaction"


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def boot_ratio_diff(a, b, rng):
    """a, b: arrays of (hits, n) per prompt for two conditions on the same prompts; difference of pooled ratios."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    point = 100 * (a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum())
    idx = rng.integers(0, len(a), (N_BOOT, len(a)))
    bs = 100 * (a[idx, 0].sum(1) / a[idx, 1].sum(1) - b[idx, 0].sum(1) / b[idx, 1].sum(1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return point, lo, hi, p


def main():
    rng = np.random.default_rng(0)
    rows = []
    for model, (lf, qf) in RUNS.items():
        if not (os.path.exists(os.path.join(OUT, lf)) and os.path.exists(os.path.join(OUT, qf))):
            continue
        L = [json.loads(x) for x in open(os.path.join(OUT, lf))]
        Q = [json.loads(x) for x in open(os.path.join(OUT, qf))]
        lk = lambda d, m: [(sum(r["rows"][d][m]), len(r["rows"][d][m])) for r in L]
        qa = lambda c: [(float(r["res"][c]), 1.0) for r in Q]
        tests = [
            ("Output, inverted: Our pipeline minus InferDPT-style", boot_ratio_diff(lk(SP, "inv"), lk(IDPT, "inv"), rng)),
            ("Output, inverted: Our pipeline minus Redaction", boot_ratio_diff(lk(SP, "inv"), lk(RED, "inv"), rng)),
            ("KV, no isolation: Our pipeline minus Redaction", boot_ratio_diff(lk(SP, "kv"), lk(RED, "kv"), rng)),
            ("QA restored: Our pipeline minus Redaction", boot_ratio_diff(qa(SP + " + restore"), qa(RED + " + restore"), rng)),
            ("QA restored: Our pipeline minus InferDPT-style", boot_ratio_diff(qa(SP + " + restore"), qa(IDPT + " + restore"), rng)),
        ]
        tp = os.path.join(OUT, TYPED.get(model, "-"))
        if os.path.exists(tp):
            T = {json.loads(x)["pi"]: json.loads(x) for x in open(tp)}
            common = [r for r in Q if r["pi"] in T]
            tests.append(("QA restored: Our pipeline minus typed redaction",
                          boot_ratio_diff([(float(r["res"][SP + " + restore"]), 1.0) for r in common],
                                          [(float(T[r["pi"]]["restored_ok"]), 1.0) for r in common], rng)))
            tests.append(("QA restored: typed minus opaque redaction",
                          boot_ratio_diff([(float(T[r["pi"]]["restored_ok"]), 1.0) for r in common],
                                          [(float(r["res"][RED + " + restore"]), 1.0) for r in common], rng)))
        adj = holm([t[1][3] for t in tests])
        f = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
        for (name, (d, lo, hi, p)), pa in zip(tests, adj):
            rows.append([model, name, f"{d:+.1f}", f"[{lo:+.1f}, {hi:+.1f}]", f(p), f(pa)])
    save_table("supp_real_significance", ["Model", "Contrast (percentage points)", "Difference", "95% CI",
                                          "p (two-sided)", "p (Holm, per model)"], rows, os.path.join(ROOT, "outputs", "tables"),
               f"Paired bootstrap over prompts ({N_BOOT:,} resamples) for the main contrasts of Table 8.")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
