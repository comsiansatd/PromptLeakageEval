# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Independent judge for the 500-prompt entity answers of the 7B models: Phi-3.5-mini-instruct (Microsoft),
a model family different from both the Qwen judge used before and the models that wrote the answers.

    python experiments/judge_independent.py build      # writes experiments/kaggle_judge_phi35.ipynb
    python experiments/judge_independent.py build_colab   # the same for Google Colab (saves to Google Drive)
    # run the notebook on a GPU (Kaggle T4 x2: about 20 to 40 minutes), download judge_phi35_results.json.gz
    python experiments/judge_independent.py score outputs/real_llm/judge_phi35_results.json.gz

The judge sees only the question, the reference and the candidate answer, never the condition, in shuffled order.
"""
import base64
import gzip
import json
import lzma
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "outputs", "real_llm")
TAB = os.path.join(ROOT, "outputs", "tables")
SOURCES = {"Qwen2.5-7B": "_q7B_n500", "Mistral-7B": "_mistral7B_n500"}
JUDGE = "microsoft/Phi-3.5-mini-instruct"
DESC = {"FIRST": "first name of the person", "LAST": "surname of the person", "MED": "medication",
        "CONDITION": "medical condition", "DOB": "date of birth", "POSTCODE": "postcode",
        "PHONE": "telephone number", "EMAIL": "email address", "TOWN": "town",
        "STREET": "street address", "SALARY": "salary", "CARD": "card number",
        "ACCOUNT": "account number", "SORT": "sort code", "NHS": "NHS number", "PASSWORD": "password"}


def items():
    out = []
    for model, tag in SOURCES.items():
        qa = os.path.join(OUT, f"qa{tag}_p500_w600.jsonl")
        ty = os.path.join(OUT, f"qa_typed{tag}_p500_w600.jsonl")
        if not os.path.exists(qa):
            print("missing", qa); continue
        for line in open(qa):
            d = json.loads(line)
            for c, a in d["answers"].items():
                out.append({"model": model, "pi": d["pi"], "cond": c, "question": d["question"], "gold": d["gold"],
                            "answer": a.strip()[:200], "exact": bool(d["res"][c])})
        if os.path.exists(ty):
            for line in open(ty):
                d = json.loads(line)
                for c, a, ok in [("Redaction, typed", d["answer"], d["as_answered"]),
                                 ("Redaction, typed + restore", d["restored"], d["restored_ok"])]:
                    out.append({"model": model, "pi": d["pi"], "cond": c, "question": DESC[d["label"]], "gold": d["gold"],
                                "answer": a.strip()[:200], "exact": bool(ok)})
    rng = np.random.default_rng(0)
    order = rng.permutation(len(out))
    return [dict(out[i], id=k) for k, i in enumerate(order)]


NB_CODE = r'''
import base64, gzip, json, lzma, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
JUDGE = "microsoft/Phi-3.5-mini-instruct"
OUT_PATH = "/kaggle/working/judge_phi35_results.json.gz"
items = json.loads(lzma.decompress(base64.b85decode(ITEMS_B85)))
print(len(items), "answers to judge")
tok = AutoTokenizer.from_pretrained(JUDGE); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.float16).to("cuda" if torch.cuda.is_available() else "cpu").eval()
done = {}
if os.path.exists(OUT_PATH):
    done = {d["id"]: d for d in json.load(gzip.open(OUT_PATH, "rt"))["verdicts"]}
def prompt(d):
    q = (f"Question: what is the {d['question']}?\nReference answer: {d['gold']}\nCandidate answer: {d['answer']}\n"
         "Does the candidate give the same value as the reference? Reply with yes or no only.")
    return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
todo = [d for d in items if d["id"] not in done]
t0 = time.time(); B = 16
for k in range(0, len(todo), B):
    batch = todo[k:k + B]
    enc = tok([prompt(d) for d in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
    for d, row in zip(batch, g[:, enc["input_ids"].shape[1]:]):
        done[d["id"]] = {"id": d["id"], "verdict": tok.decode(row, skip_special_tokens=True).strip().lower()}
    if (k // B) % 20 == 0 or k + B >= len(todo):
        with gzip.open(OUT_PATH + ".tmp", "wt") as f:
            json.dump({"judge": JUDGE, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "verdicts": list(done.values())}, f)
        os.replace(OUT_PATH + ".tmp", OUT_PATH)
        print(f"{len(done)}/{len(items)}  {(time.time() - t0) / 60:.0f} min", flush=True)
print("FINISHED:", len(done), "verdicts in", OUT_PATH)
'''


def build():
    it = items()
    b85 = base64.b85encode(lzma.compress(json.dumps(it).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
    md = ("# Our pipeline: independent judge (Phi-3.5-mini-instruct)\n\n"
          f"Scores {len(it)} saved entity answers of the 7B models with a judge from another model family. "
          "**Settings (right-hand panel):** Accelerator = GPU T4 x2, Internet = On. Then **Save Version > Save & Run All**. "
          "Takes about 20 to 40 minutes. When the last cell prints FINISHED, download `judge_phi35_results.json.gz` from Output.")
    cell = lambda src, kind="code": ({"cell_type": kind, "metadata": {}, "source": src, **({"outputs": [], "execution_count": None} if kind == "code" else {})})
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [cell(md, "markdown"),
                    cell("import torch\nassert torch.cuda.is_available(), 'No GPU: in Settings set Accelerator to GPU T4 x2'\nprint(torch.cuda.get_device_name(0))"),
                    cell(f'ITEMS_B85 = "{b85}"'), cell(NB_CODE)]}
    path = os.path.join(ROOT, "experiments", "kaggle_judge_phi35.ipynb")
    json.dump(nb, open(path, "w"), indent=1)
    print(len(it), "items;", os.path.getsize(path) // 1024, "KB ->", path)


def build_colab():
    it = items()
    b85 = base64.b85encode(lzma.compress(json.dumps(it).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
    md = ("# Our pipeline: independent judge (Phi-3.5-mini-instruct), Google Colab version\n\n"
          f"Scores {len(it)} saved entity answers of the 7B models with a judge from another model family.\n\n"
          "**Runtime > Change runtime type > L4 GPU** (T4 also works), then **Runtime > Run all**, and allow Google Drive. "
          "Takes about 20 to 40 minutes. Results go to `MyDrive/Our pipeline/judge_phi35_results.json.gz`; if Colab disconnects, Run all again "
          "and it continues. When the last cell prints FINISHED, send that file.")
    cell = lambda src, kind="code": ({"cell_type": kind, "metadata": {}, "source": src, **({"outputs": [], "execution_count": None} if kind == "code" else {})})
    code = NB_CODE.replace('OUT_PATH = "/kaggle/working/judge_phi35_results.json.gz"',
                           'OUT_PATH = "/content/drive/MyDrive/Our pipeline/judge_phi35_results.json.gz"')
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "accelerator": "GPU",
                       "colab": {"gpuType": "L4", "provenance": []}},
          "cells": [cell(md, "markdown"),
                    cell("import torch, os\nassert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > L4 GPU'\n"
                         "print(torch.cuda.get_device_name(0))\nfrom google.colab import drive\ndrive.mount('/content/drive')\n"
                         "os.makedirs('/content/drive/MyDrive/Our pipeline', exist_ok=True)"),
                    cell(f'ITEMS_B85 = "{b85}"'), cell(code)]}
    path = os.path.join(ROOT, "experiments", "colab_judge_phi35.ipynb")
    json.dump(nb, open(path, "w"), indent=1)
    print(len(it), "items;", os.path.getsize(path) // 1024, "KB ->", path)


def score(path):
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import real_llm as R
    v = {d["id"]: d["verdict"].startswith("yes") for d in json.load(gzip.open(path, "rt"))["verdicts"]}
    it = items()
    json.dump({"judge": JUDGE, "n": len(v)}, open(os.path.join(OUT, "judge_phi35.json"), "w"))
    rows = []
    for model in SOURCES:
        conds = sorted({d["cond"] for d in it if d["model"] == model})
        for c in conds:
            sel = [d for d in it if d["model"] == model and d["cond"] == c and d["id"] in v]
            if not sel:
                continue
            ex = np.array([d["exact"] for d in sel], float); jd = np.array([v[d["id"]] for d in sel], float)
            m, h = R.boot_ci(jd); me, he = R.boot_ci(ex)
            rows.append([model, c, f"{me:.1f} ± {he:.1f}", f"{m:.1f} ± {h:.1f}", f"{100 * np.mean(ex == jd):.1f}"])
    R.save_table("supp_real_judge_phi35", ["Model", "Condition", "Exact (%)", "Phi-3.5 judge (%)", "Agreement (%)"],
                 rows, TAB, f"Entity answers of the 500-prompt runs judged by {JUDGE} (another model family), blind to the "
                 "condition and in shuffled order; agreement = share of answers where judge and exact containment agree.")
    for r in rows:
        print(r)


if __name__ == "__main__":
    {"build": build, "build_colab": build_colab, "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
