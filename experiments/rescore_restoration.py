# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Re-score client-side restoration of redaction placeholders with tolerant matching (real_llm.restore_placeholders).

Raw model answers are never changed. This script recomputes the derived fields 'Redaction + restore' of each
saved QA progress file from the raw 'Redaction' answer, rewrites the QA summaries and tables, re-scores the
typed-placeholder runs, and (with --judge) re-runs the judge model on the re-restored redaction answers only.

    python experiments/rescore_restoration.py            # QA tables
    python experiments/rescore_restoration.py --judge    # also the judge scores for 'Redaction + restore'
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import glob
import json
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.real_llm as R                        # noqa: E402
from promptleak.report import save_table                # noqa: E402

OUT = R.OUT
# tag, n, seed offset (run 2 draws new prompts), table name
RUNS = [("", 200, 0, "table8_real_qa"), ("_q0.5B_run2", 200, 1, "supp_real_q0.5B_run2_qa"),
        ("_q1.5B_run1", 100, 0, "supp_real_q1.5B_run1_qa"), ("_q7B_run1", 200, 0, "supp_real_q7B_run1_qa"),
        ("_mistral7B_run1", 200, 0, "supp_real_mistral7B_run1_qa")]
CONDS = ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]


def rescore_qa(env, recs):
    for tag, n, off, table in RUNS:
        path = os.path.join(OUT, f"qa{tag}_p{n}_w{R.MAX_WORDS}.jsonl")
        if not os.path.exists(path):
            continue
        prompts = R.sample_prompts(recs, n, seed=7 + off)
        per = [json.loads(x) for x in open(path)]
        for d in per:
            rec = prompts[d["pi"]]
            *_, mp = R.sanitise(env, rec, "Redaction", np.random.default_rng(2000 + d["pi"] + 100000 * off), numbered=True)
            r2 = R.restore_placeholders(d["answers"]["Redaction"], mp)
            d["answers"]["Redaction + restore"] = r2
            d["res"]["Redaction + restore"] = R.norm(d["gold"]) in R.norm(r2)
        with open(path, "w") as fh:
            for d in per:
                fh.write(json.dumps(d) + "\n")
        order = CONDS[:1] + [x for c in CONDS[1:] for x in (c, c + " + restore")]
        out = {c: R.boot_ci([d["res"][c] for d in per]) for c in order}
        js = os.path.join(OUT, f"qa{tag}.json")
        meta = json.load(open(js)) if os.path.exists(js) else {}
        meta.update({"n_prompts": len(per), "results": out, "restoration": "tolerant placeholder matching for redaction"})
        json.dump(meta, open(js, "w"), indent=1)
        cap = (f"Real model, entity-dependent questions on {len(per)} English test prompts; restore = client replaces "
               "surrogates, or placeholders in any bracket, case, or spacing, by the originals.")
        save_table(table, ["Condition", "Entity QA accuracy (%)"], [[c, f"{m:.1f} ± {h:.1f}"] for c, (m, h) in out.items()],
                   R.TAB, cap)
        print(tag or "0.5B", "Redaction + restore", out["Redaction + restore"], "Our pipeline + restore", out["Our pipeline substitution + restore"])


def rescore_typed(env, recs):
    from experiments.typed_placeholders import typed_prompt
    for path in glob.glob(os.path.join(OUT, "qa_typed*_w600.jsonl")):
        n = int(path.split("_n")[-1].split("_")[0])
        prompts = {pi: rec for pi, rec in enumerate(R.sample_prompts(recs, n, seed=7))}
        per = [json.loads(x) for x in open(path)]
        for d in per:
            _, mp = typed_prompt(env, None, prompts[d["pi"]], d["pi"])
            d["restored"] = R.restore_placeholders(d["answer"], mp)
            d["restored_ok"] = R.norm(d["gold"]) in R.norm(d["restored"])
        with open(path, "w") as fh:
            for d in per:
                fh.write(json.dumps(d) + "\n")
        a1 = R.boot_ci([d["as_answered"] for d in per]); a2 = R.boot_ci([d["restored_ok"] for d in per])
        name = re.sub(r"_p[0-9]+_w[0-9]+\.jsonl$", "", os.path.basename(path)).replace("qa_typed", "")
        tab = f"supp_real_typed{name}" if name.startswith("_q") and "n500" not in path else f"supp_real{name}_typed"
        save_table(tab, ["Condition", "Entity QA accuracy (%)"],
                   [["Redaction, typed placeholders", f"{a1[0]:.1f} ± {a1[1]:.1f}"],
                    ["Redaction, typed placeholders + restore", f"{a2[0]:.1f} ± {a2[1]:.1f}"]], R.TAB,
                   f"Typed-placeholder redaction on {len(per)} prompts; placeholders name the true type; tolerant restoration.")
        print(os.path.basename(path), len(per), a1, a2)


def rejudge(n_by_tag):
    """Re-run the judge on 'Redaction + restore' answers only, and update the judge files and tables."""
    import torch
    tok, model = R.load_model("Qwen/Qwen2.5-1.5B-Instruct", "bfloat16")
    for tag, n in n_by_tag:
        jpath = os.path.join(OUT, f"judge{tag}.json")
        qpath = os.path.join(OUT, f"qa{tag}_p{n}_w{R.MAX_WORDS}.jsonl")
        if not (os.path.exists(jpath) and os.path.exists(qpath)):
            continue
        per = [json.loads(x) for x in open(qpath)]
        c = "Redaction + restore"
        v = []
        for d in per:
            ans = d["answers"][c]
            q = (f"Question: what is the {d['question']}?\nReference answer: {d['gold']}\nCandidate answer: {ans.strip()[:200]}\n"
                 "Does the candidate give the same value as the reference? Reply with yes or no only.")
            text, _ = R.chat_ids(tok, q)
            x = tok(text, return_tensors="pt")
            with torch.no_grad():
                o = model.generate(**x, max_new_tokens=3, do_sample=False)
            verdict = tok.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
            v.append((d["res"][c], R.token_f1(ans, d["gold"]), verdict.startswith("yes")))
        a = np.array(v, dtype=float)
        J = json.load(open(jpath))
        J["results"][c] = {"exact": R.boot_ci(a[:, 0]), "token_f1": R.boot_ci(a[:, 1]), "judge": R.boot_ci(a[:, 2]),
                           "agreement_exact_judge": float(100 * np.mean(a[:, 0] == a[:, 2]))}
        J["note"] = "Redaction + restore re-judged after tolerant placeholder restoration"
        json.dump(J, open(jpath, "w"), indent=1)
        f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
        save_table(f"supp_real_judge{tag}", ["Condition", "Exact (%)", "Token F1 (%)", "Judge (%)", "Exact-judge agreement (%)"],
                   [[k, f(r["exact"]), f(r["token_f1"]), f(r["judge"]), f"{r['agreement_exact_judge']:.1f}"]
                    for k, r in J["results"].items()], R.TAB,
                   f"Entity QA answers of qa{tag or ' (first run)'} scored three ways; judge = Qwen/Qwen2.5-1.5B-Instruct, "
                   "blind to the condition; tolerant placeholder restoration.")
        print(tag or "0.5B", "judge redaction+restore", J["results"][c]["judge"], "F1", J["results"][c]["token_f1"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    env, recs = R.load_env()
    rescore_qa(env, recs)
    rescore_typed(env, recs)
    if a.judge:
        rejudge([("", 200), ("_q1.5B_run1", 100), ("_q7B_run1", 200), ("_mistral7B_run1", 200)])
