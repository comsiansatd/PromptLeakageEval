# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Typed-placeholder redaction on a real model (entity QA with client-side restoration).

Every flagged token is replaced by a placeholder that names its type and a per-value number, e.g.
[MEDICATION_1]. The type is the token's true identifier type (a falsely flagged token becomes [ENTITY_k]),
which is the best case for redaction: a deployed system would have to predict the type, and a
character-level type classifier (promptleak/typer.py) mislabels many synthetic names and drug names.
The prompts, questions, and scoring are those of the QA stage of experiments/real_llm.py, so the result
can be set beside the 'Redaction' (opaque [ENTITY_k]) and 'Our pipeline substitution' rows.

    python experiments/typed_placeholders.py --model Qwen/Qwen2.5-0.5B-Instruct --n 200
    python experiments/typed_placeholders.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 100
    python experiments/typed_placeholders.py --tasks-only            # typed tasks for the GPU notebook
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import json
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.real_llm as R                       # noqa: E402
from promptleak.report import save_table               # noqa: E402
from promptleak.typer import PLACEHOLDER, Typer        # noqa: E402

OUT = R.OUT


def typed_prompt(env, typer, rec, pi):
    """Typed-placeholder version of a prompt and the client's placeholder->original map. The placeholder
    names the token's true type (best case for redaction); typer is unused and kept for the interface."""
    _, _, _, mask, _ = env.sanitise(rec, R.DEFENCES["Redaction"], np.random.default_rng(2000 + pi), R.EPS)
    words = list(rec["tokens"]); restore = {}; seen = {}; count = {}
    for i in np.where(mask)[0]:
        w = rec["tokens"][i]
        if w not in seen:
            t = PLACEHOLDER.get(rec["labels"][i], "ENTITY")
            count[t] = count.get(t, 0) + 1
            seen[w] = f"[{t}_{count[t]}]"
        restore[seen[w]] = w
        words[i] = seen[w]
    return words, restore


def qa_items(env, recs, typer, n, seed=7):
    for pi, rec in enumerate(R.sample_prompts(recs, n, seed=seed)):
        present = [t for t in R.QA_ORDER if t in rec["labels"]]
        if not present:
            continue
        lab = present[pi % len(present)]
        i0 = rec["labels"].index(lab); i1 = i0
        while i1 + 1 < len(rec["labels"]) and rec["labels"][i1 + 1] == lab:
            i1 += 1
        gold = " ".join(rec["tokens"][i0:i1 + 1])
        q = f"\n\nQuestion: From the text above, what is the {R.DESC[lab]}? Reply with the value only."
        words, restore = typed_prompt(env, typer, rec, pi)
        yield pi, lab, gold, " ".join(words) + q, restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tasks-only", action="store_true")
    a = ap.parse_args()
    env, recs = R.load_env()
    typer = None   # placeholders use the true type (see experiments/typed_placeholders.py)
    if a.tasks_only:
        items = [{"pi": pi, "label": lab, "gold": gold, "content": c, "restore": rs}
                 for pi, lab, gold, c, rs in qa_items(env, recs, typer, a.n)]
        json.dump(items, open(os.path.join(OUT, f"typed_tasks_n{a.n}.json"), "w"))
        print(len(items), "typed QA tasks")
        return
    short = a.model.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "q")
    path = os.path.join(OUT, f"qa_typed_{short}_p{a.n}_w{R.MAX_WORDS}.jsonl")
    done = {json.loads(l)["pi"] for l in open(path)} if os.path.exists(path) else set()
    tok, model = R.load_model(a.model, a.dtype)
    t0 = time.time()
    for k, (pi, lab, gold, content, restore) in enumerate(qa_items(env, recs, typer, a.n)):
        if pi in done:
            continue
        ans = R.llm_generate(model, tok, content, 24)
        rest = R.restore_placeholders(ans, restore)
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "label": lab, "gold": gold, "answer": ans, "restored": rest,
                                 "as_answered": R.norm(gold) in R.norm(ans), "restored_ok": R.norm(gold) in R.norm(rest)}) + "\n")
        if (k + 1) % 25 == 0:
            print(f"typed {k + 1}/{a.n}", time.strftime("%H:%M:%S"), flush=True)
    per = [json.loads(l) for l in open(path)]
    a1 = R.boot_ci([d["as_answered"] for d in per]); a2 = R.boot_ci([d["restored_ok"] for d in per])
    json.dump({"model": a.model, "n_prompts": len(per), "as_answered": a1, "restored": a2},
              open(os.path.join(OUT, f"qa_typed_{short}.json"), "w"), indent=1)
    save_table(f"supp_real_typed_{short}", ["Condition", "Entity QA accuracy (%)"],
               [["Redaction, typed placeholders", f"{a1[0]:.1f} ± {a1[1]:.1f}"],
                ["Redaction, typed placeholders + restore", f"{a2[0]:.1f} ± {a2[1]:.1f}"]], R.TAB,
               f"Real model {a.model.split('/')[-1]}, entity questions on {len(per)} English test prompts (same prompts "
               "as the QA stage); placeholders name the true identifier type (best case for redaction).")
    print(a1, a2, f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
