# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Prepare the 7B-model runs (Qwen2.5-7B-Instruct) for a free GPU notebook, and score what it returns.

The privacy layer works on text before the model, so all sanitisation and all attacker inversion run
here, with the same cells, detector, prompts and seeds as the first run of experiments/real_llm.py.
The notebooks (experiments/kaggle_7b.ipynb for Qwen2.5-7B, experiments/kaggle_mistral7b.ipynb for
Mistral-7B-Instruct-v0.3) only run the model: it reads the sanitised prompts, reads
the layer-0 value cache and matches it to the vocabulary, generates the responses, and answers the
entity questions. Its output file is scored here.

    python experiments/kaggle_7b_tasks.py build                     # writes outputs/real_llm/kaggle_7b_tasks.json.gz
    python experiments/kaggle_7b_tasks.py score <kaggle_results.json.gz> [tag]     # tag: _q7B_run1 (default), _mistral7B_run1
    python experiments/kaggle_7b_tasks.py aggregate <kaggle_results.json.gz> [tag]  # leak/qa json and supp_real{tag}_* tables

Larger second round (500 leakage and 500 QA prompts, typed-placeholder redaction, a summarisation task):

    python experiments/kaggle_7b_tasks.py build2                    # writes outputs/real_llm/kaggle_v2_tasks.json.gz
    python experiments/kaggle_7b_tasks.py score2 <results.json.gz> <tag>  # e.g. _q7B_n500, _mistral7B_n500
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import gzip
import json
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.real_llm as R                       # noqa: E402

OUT = R.OUT
TASKS = os.path.join(OUT, "kaggle_7b_tasks.json.gz")
N_LEAK, N_QA = 100, 200


def build():
    env, recs = R.load_env()
    leak, qa = [], []
    for pi, rec in enumerate(R.sample_prompts(recs, N_LEAK, seed=42)):
        for name in R.DEFENCES:
            words, *_ = R.sanitise(env, rec, name, np.random.default_rng(1000 + pi))
            leak.append({"pi": pi, "defence": name, "content": " ".join(words)})
    for pi, rec in enumerate(R.sample_prompts(recs, N_QA, seed=7)):
        present = [t for t in R.QA_ORDER if t in rec["labels"]]
        if not present:
            continue
        lab = present[pi % len(present)]
        q = f"\n\nQuestion: From the text above, what is the {R.DESC[lab]}? Reply with the value only."
        for c in ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]:
            words, *_ = R.sanitise(env, rec, c, np.random.default_rng(2000 + pi), numbered=True)
            qa.append({"pi": pi, "cond": c, "content": " ".join(words) + q})
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(TASKS, "wt") as f:
        json.dump({"leak": leak, "qa": qa, "max_new_leak": 128, "max_new_qa": 24}, f)
    print(len(leak), "leakage tasks,", len(qa), "QA tasks ->", TASKS, os.path.getsize(TASKS), "bytes")


def score(path, tag="_q7B_run1"):
    """Rebuild every per-prompt record exactly as real_llm.py does, from the notebook's raw outputs."""
    env, recs = R.load_env()
    with gzip.open(path, "rt") as f:
        res = json.load(f)
    R.RUN.update({"tag": tag, "seed_off": 0})
    kv = {(d["pi"], d["defence"]): d for d in res["leak"]}
    prompts = R.sample_prompts(recs, N_LEAK, seed=42)
    path_l = os.path.join(OUT, f"leak{tag}_p{N_LEAK}_w{R.MAX_WORDS}.jsonl")
    with open(path_l, "w") as fh:
        for pi, rec in enumerate(prompts):
            if not all((pi, n) in kv for n in R.DEFENCES):
                continue
            this = {k: {"kv_tok": [], "kv": [], "echo": [], "sfx": [], "inv": []} for k in R.DEFENCES}
            for name in R.DEFENCES:
                words, chan, mask, ids, _ = R.sanitise(env, rec, name, np.random.default_rng(1000 + pi))
                d = kv[(pi, name)]
                assert d["content"] == " ".join(words), "task file and scoring disagree"
                ok_tok, offs, start, out_text = d["ok_tok"], d["offsets"], d["start"], d["output"]
                this[name]["kv_tok"].append(float(np.mean(ok_tok)))
                spans, c = [], start
                for w in words:
                    spans.append((c, c + len(w))); c += len(w) + 1
                for i, lab in enumerate(rec["labels"]):
                    if lab == "O":
                        continue
                    a, b = spans[i]
                    toks = [j for j, (s0, e0) in enumerate(offs) if e0 > a and s0 < b]
                    kv_ok = all(ok_tok[j] for j in toks)
                    spec = chan[i] if mask[i] or R.DEFENCES[name].input_mech == "inferdpt" else ("id", None)
                    gold, obs_word = int(ids[i]), words[i]
                    obs_id = env.v.stoi.get(obs_word, -1)
                    guess = R.invert(env, lab, obs_id, spec) if (kv_ok and obs_id >= 0) or spec[0] == "redact" else -1
                    this[name]["kv"].append(bool(guess == gold))
                    echoed = R.in_text(obs_word, out_text) if spec[0] != "redact" else False
                    this[name]["echo"].append(bool(echoed))
                    this[name]["sfx"].append(bool(R.in_text(rec["tokens"][i], out_text)))
                    g2 = R.invert(env, lab, obs_id, spec) if (echoed and obs_id >= 0) else env.prior_map.get(lab, -1)
                    this[name]["inv"].append(bool(g2 == gold))
            fh.write(json.dumps({"pi": pi, "rows": this, "examples": []}) + "\n")
    # QA
    ans = {(d["pi"], d["cond"]): d["answer"] for d in res["qa"]}
    path_q = os.path.join(OUT, f"qa{tag}_p{N_QA}_w{R.MAX_WORDS}.jsonl")
    with open(path_q, "w") as fh:
        for pi, rec in enumerate(R.sample_prompts(recs, N_QA, seed=7)):
            present = [t for t in R.QA_ORDER if t in rec["labels"]]
            if not present or (pi, "Unprotected") not in ans:
                continue
            lab = present[pi % len(present)]
            i0 = rec["labels"].index(lab); i1 = i0
            while i1 + 1 < len(rec["labels"]) and rec["labels"][i1 + 1] == lab:
                i1 += 1
            gold = " ".join(rec["tokens"][i0:i1 + 1]); g = R.norm(gold)
            got, answers = {}, {}
            for c in ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]:
                *_, mapping = R.sanitise(env, rec, c, np.random.default_rng(2000 + pi), numbered=True)
                a = ans[(pi, c)]
                got[c] = g in R.norm(a); answers[c] = a
                if c != "Unprotected":
                    r2 = R.restore_any(c, a, mapping)
                    got[c + " + restore"] = g in R.norm(r2); answers[c + " + restore"] = r2
            fh.write(json.dumps({"pi": pi, "label": lab, "res": got, "question": R.DESC[lab],
                                 "gold": gold, "answers": answers}) + "\n")
    print("wrote", path_l, "and", path_q, "| model:", res.get("model"), "| GPU:", res.get("gpu"))


def aggregate(path, tag="_q7B_run1"):
    """Bootstrap over prompts, as at the end of real_llm.stage_leak and stage_qa, from the scored records."""
    with gzip.open(path, "rt") as f:
        meta = json.load(f)
    name = meta.get("model", "").split("/")[-1]
    hw = f"fp16, {len(meta.get('gpu', []))}x {meta['gpu'][0].replace('Tesla ', '')}" if meta.get("gpu") else "fp16"
    per = [json.loads(line) for line in open(os.path.join(OUT, f"leak{tag}_p{N_LEAK}_w{R.MAX_WORDS}.jsonl"))]
    res = {}
    for k in R.DEFENCES:
        res[k] = {"kv_tok": R.boot_ci([np.mean(d["rows"][k]["kv_tok"]) for d in per])}
        for m in ["kv", "echo", "sfx", "inv"]:
            res[k][m] = R.boot_ratio([(sum(d["rows"][k][m]), len(d["rows"][k][m])) for d in per])
    n_tok = sum(len(d["rows"]["Unprotected"]["kv"]) for d in per)
    json.dump({"model": meta.get("model"), "n_prompts": len(per), "n_sensitive_tokens": n_tok, "results": res, "examples": []},
              open(os.path.join(OUT, f"leak{tag}.json"), "w"), indent=1)
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    R.save_table(f"supp_real{tag}_leak", ["Input defence", "KV tokens recovered (%)", "KV TRF1 (%)", "Echo rate (%)",
                                          "Output, face value (%)", "Output, with inversion (%)"],
                 [[k, f(r["kv_tok"]), f(r["kv"]), f(r["echo"]), f(r["sfx"]), f(r["inv"])] for k, r in res.items()], R.TAB,
                 f"Real model {name} ({hw}), {len(per)} English test prompts ({n_tok} sensitive tokens), eps={R.EPS}; "
                 "share of sensitive tokens ± 95% half-width of a bootstrap over prompts. "
                 "KV: layer-0 value cache read without isolation.")
    perq = [json.loads(line) for line in open(os.path.join(OUT, f"qa{tag}_p{N_QA}_w{R.MAX_WORDS}.jsonl"))]
    conds = ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]
    order = conds[:1] + [x for c in conds[1:] for x in (c, c + " + restore")]
    vals, per_type = {c: [] for c in order}, {}
    for d in perq:
        for c in order:
            vals[c].append(d["res"][c]); per_type.setdefault(d["label"], {}).setdefault(c, []).append(d["res"][c])
    out = {c: R.boot_ci(v) for c, v in vals.items()}
    json.dump({"model": meta.get("model"), "n_prompts": len(perq), "results": out,
               "per_type": {t: {c: [float(np.mean(v)) * 100, len(v)] for c, v in d.items()} for t, d in per_type.items()}},
              open(os.path.join(OUT, f"qa{tag}.json"), "w"), indent=1)
    R.save_table(f"supp_real{tag}_qa", ["Condition", "Entity QA accuracy (%)"],
                 [[c, f"{m:.1f} ± {h:.1f}"] for c, (m, h) in out.items()], R.TAB,
                 f"Real model {name}, entity-dependent questions on {len(perq)} English test prompts; "
                 "restore = client replaces surrogates or numbered placeholders by the originals.")
    print(json.dumps({"leak": res, "qa": out}, indent=1))


# --------------------------------------------------------------------------- second round (review 3)
TASKS2 = os.path.join(OUT, "kaggle_v2_tasks.json.gz")
N2_LEAK, N2_QA, N2_SUMM = 500, 500, 150
QA_CONDS = ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]
SUMM_Q = ("\n\nSummarise the text above in at most three sentences. Keep every name, date, place, medication, "
          "and condition that it mentions.")


def summ_prompts(recs, n, seed=11):
    pool = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en" and r["domain"] == "clinical"
            and len(r["tokens"]) <= R.MAX_WORDS and any(l != "O" for l in r["labels"])]
    return [recs[i] for i in np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False)]


def gold_values(rec):
    """Gold sensitive values of a record as strings (consecutive tokens of one label joined)."""
    vals, cur, lab = [], [], None
    for t, l in zip(rec["tokens"], rec["labels"]):
        if l != "O" and l == lab:
            cur.append(t)
        else:
            if cur:
                vals.append(" ".join(cur))
            cur, lab = ([t], l) if l != "O" else ([], None)
    if cur:
        vals.append(" ".join(cur))
    return sorted(set(vals))


def build2():
    from experiments.typed_placeholders import typed_prompt
    from promptleak.typer import Typer
    env, recs = R.load_env()
    typer = None   # placeholders use the true type (see experiments/typed_placeholders.py)
    leak, qa, summ = [], [], []
    for pi, rec in enumerate(R.sample_prompts(recs, N2_LEAK, seed=42)):
        for name in R.DEFENCES:
            words, *_ = R.sanitise(env, rec, name, np.random.default_rng(1000 + pi))
            leak.append({"pi": pi, "defence": name, "content": " ".join(words)})
    for pi, rec in enumerate(R.sample_prompts(recs, N2_QA, seed=7)):
        present = [t for t in R.QA_ORDER if t in rec["labels"]]
        if not present:
            continue
        lab = present[pi % len(present)]
        q = f"\n\nQuestion: From the text above, what is the {R.DESC[lab]}? Reply with the value only."
        for c in QA_CONDS:
            words, *_ = R.sanitise(env, rec, c, np.random.default_rng(2000 + pi), numbered=True)
            qa.append({"pi": pi, "cond": c, "content": " ".join(words) + q})
        words, _ = typed_prompt(env, typer, rec, pi)
        qa.append({"pi": pi, "cond": "Redaction, typed", "content": " ".join(words) + q})
    for pi, rec in enumerate(summ_prompts(recs, N2_SUMM)):
        for c in ["Unprotected", "Our pipeline substitution"]:
            words, *_ = R.sanitise(env, rec, c, np.random.default_rng(3000 + pi), numbered=True)
            summ.append({"pi": pi, "cond": c, "content": " ".join(words) + SUMM_Q})
        words, _ = typed_prompt(env, typer, rec, pi)
        summ.append({"pi": pi, "cond": "Redaction, typed", "content": " ".join(words) + SUMM_Q})
    with gzip.open(TASKS2, "wt") as f:
        json.dump({"leak": leak, "qa": qa, "summ": summ, "max_new_leak": 128, "max_new_qa": 24, "max_new_summ": 128,
                   "n_leak": N2_LEAK, "n_qa": N2_QA, "n_summ": N2_SUMM}, f)
    print(len(leak), "leakage,", len(qa), "QA,", len(summ), "summarisation tasks ->", TASKS2, os.path.getsize(TASKS2), "bytes")


def score2(path, tag):
    """Score a second-round results file: leakage and QA as in score(), plus typed redaction and summaries."""
    from experiments.typed_placeholders import typed_prompt
    from promptleak.typer import Typer
    global N_LEAK, N_QA
    N_LEAK, N_QA = N2_LEAK, N2_QA
    old = R.sample_prompts
    score(path, tag)                                   # leakage and the four numbered QA conditions
    aggregate(path, tag)
    env, recs = R.load_env()
    typer = None   # placeholders use the true type (see experiments/typed_placeholders.py)
    with gzip.open(path, "rt") as f:
        res = json.load(f)
    ans = {(d["pi"], d["cond"]): d["answer"] for d in res["qa"]}
    typed = []
    for pi, rec in enumerate(R.sample_prompts(recs, N2_QA, seed=7)):
        present = [t for t in R.QA_ORDER if t in rec["labels"]]
        if not present or (pi, "Redaction, typed") not in ans:
            continue
        lab = present[pi % len(present)]
        i0 = rec["labels"].index(lab); i1 = i0
        while i1 + 1 < len(rec["labels"]) and rec["labels"][i1 + 1] == lab:
            i1 += 1
        gold = " ".join(rec["tokens"][i0:i1 + 1])
        _, restore = typed_prompt(env, typer, rec, pi)
        a = ans[(pi, "Redaction, typed")]; r2 = R.restore_placeholders(a, restore)
        typed.append({"pi": pi, "label": lab, "gold": gold, "answer": a, "restored": r2,
                      "as_answered": R.norm(gold) in R.norm(a), "restored_ok": R.norm(gold) in R.norm(r2)})
    with open(os.path.join(OUT, f"qa_typed{tag}_p{N2_QA}_w{R.MAX_WORDS}.jsonl"), "w") as fh:
        for d in typed:
            fh.write(json.dumps(d) + "\n")
    a1 = R.boot_ci([d["as_answered"] for d in typed]); a2 = R.boot_ci([d["restored_ok"] for d in typed])
    R.save_table(f"supp_real{tag}_typed", ["Condition", "Entity QA accuracy (%)"],
                 [["Redaction, typed placeholders", f"{a1[0]:.1f} ± {a1[1]:.1f}"],
                  ["Redaction, typed placeholders + restore", f"{a2[0]:.1f} ± {a2[1]:.1f}"]], R.TAB,
                 f"Real model {res.get('model', '').split('/')[-1]}, typed-placeholder redaction on {len(typed)} prompts.")
    # summarisation: entity recall after restoration, and ROUGE-L against the unprotected summary
    from promptleak.simulation import lcs_f1
    sm = {(d["pi"], d["cond"]): d["answer"] for d in res.get("summ", [])}
    rows = {c: {"recall": [], "rouge": []} for c in ["Unprotected", "Our pipeline substitution", "Redaction, typed"]}
    for pi, rec in enumerate(summ_prompts(recs, N2_SUMM)):
        if (pi, "Unprotected") not in sm:
            continue
        gv = gold_values(rec); base = sm[(pi, "Unprotected")]
        maps = {"Unprotected": {},
                "Our pipeline substitution": R.sanitise(env, rec, "Our pipeline substitution", np.random.default_rng(3000 + pi), numbered=True)[-1],
                "Redaction, typed": typed_prompt(env, typer, rec, pi)[1]}
        for c in rows:
            if (pi, c) not in sm:
                continue
            out = R.restore_any(c, sm[(pi, c)], maps[c])
            rows[c]["recall"].append(np.mean([R.norm(v) in R.norm(out) for v in gv]) if gv else 1.0)
            rows[c]["rouge"].append(lcs_f1(out.split(), base.split()))
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    R.save_table(f"supp_real{tag}_summ", ["Condition", "Gold values kept in summary after restoration (%)",
                                          "ROUGE-L F1 vs unprotected summary (%)"],
                 [[c, f(R.boot_ci(v["recall"])), f(R.boot_ci(v["rouge"]))] for c, v in rows.items()], R.TAB,
                 f"Summarisation of {len(rows['Unprotected']['recall'])} clinical notes; restoration replaces surrogates "
                 "or typed placeholders by the originals on the client.")
    print("typed", a1, a2)


if __name__ == "__main__":
    {"build": lambda: build(),
     "score": lambda: score(sys.argv[2], *(sys.argv[3:4])),
     "aggregate": lambda: aggregate(sys.argv[2], *(sys.argv[3:4])),
     "build2": lambda: build2(),
     "score2": lambda: score2(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
