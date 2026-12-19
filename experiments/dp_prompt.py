# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""DP-Prompt baseline (Utpala, Hooker and Chen, Findings of EMNLP 2023) on the real model.

The client paraphrases the prompt with a small local language model, sampling every output token from
clipped logits at temperature T. Each logit is clipped to [max - B, max] with B = 20, so the utility range is
B and each sampled token is an exponential-mechanism draw with eps_token = 2 B / T; the guarantee for a whole
paraphrase is the sum over its tokens. With B = 10 the paraphrases were word salad at any temperature we
tried; B = 20 and B = 40 gave identical text, so B = 20 bounds the logits that matter. The paraphraser is google/flan-t5-base (the smallest model in the
DP-Prompt paper), run on CPU on chunks of at most 60 words.

There is no restoration: a paraphrase has no surrogate-to-original map. Leakage is measured as for the other
defences: the layer-0 value cache of the target model (Qwen2.5-0.5B-Instruct) is inverted to text and searched
for each original sensitive word, and the target model's output is searched for it. There is no mechanism to
invert, so the output leakage with inversion equals the face-value leakage.

    python experiments/dp_prompt.py --stage leak     # T = 0.75 (eps per token 53)
    python experiments/dp_prompt.py --stage qa       # T = 0.75
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_llm as R                                             # noqa: E402
from promptleak.report import save_table                         # noqa: E402

PARA = "google/flan-t5-base"
B = 20.0
TEMPS = [0.75]
CHUNK = 60
# the first LIMIT prompts of the Table 10 samples (same prompts, so results pair with Table 10)
LIMIT = {"leak": int(os.environ.get("EXTRA_LEAK_LIMIT", 100)), "qa": int(os.environ.get("EXTRA_QA_LIMIT", 200))}


class Paraphraser:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(PARA)
        self.m = AutoModelForSeq2SeqLM.from_pretrained(PARA).eval()

        class Clip(LogitsProcessor):
            def __call__(self, input_ids, scores):
                mx = scores.max(-1, keepdim=True).values
                return torch.maximum(scores, mx - B)
        self.lp = LogitsProcessorList([Clip()])

    def chunks(self, words):
        out, cur = [], []
        for w in words:
            cur.append(w)
            if (w in {".", "?", "!"} and len(cur) >= 8) or len(cur) >= CHUNK:
                out.append(cur); cur = []
        if cur:
            out.append(cur)
        return out

    def __call__(self, words, T, seed):
        torch = self.torch
        torch.manual_seed(seed)
        res = []
        for ch in self.chunks(words):
            enc = self.tok("Paraphrase the following text: " + " ".join(ch), return_tensors="pt",
                           truncation=True, max_length=256)
            with torch.no_grad():
                g = self.m.generate(**enc, do_sample=True, temperature=T, top_k=0, top_p=1.0,
                                    logits_processor=self.lp, max_new_tokens=int(1.5 * len(ch)) + 8)
            res.append(self.tok.decode(g[0], skip_special_tokens=True))
        return " ".join(res)


def stage_leak(P, recs, tok, model, n):
    V, VV = R.value_table(model)
    prompts = R.sample_prompts(recs, n, seed=42)
    path = os.path.join(R.OUT, f"leak_dpprompt_p{n}.jsonl")
    done = {json.loads(l)["pi"] for l in open(path)} if os.path.exists(path) else set()
    for pi, rec in enumerate(prompts):
        if pi >= LIMIT["leak"]:
            break
        if pi in done:
            continue
        rows, ex = {}, {}
        for T in TEMPS:
            content = P(rec["tokens"], T, 1000 + pi)
            text, start = R.chat_ids(tok, content)
            enc = tok(text, return_tensors="pt")
            rec_ids = R.kv_invert(V, VV, R.kv_values(model, enc["input_ids"]))
            kv_text = tok.decode(rec_ids)              # the chat template itself holds no sensitive words
            out_text = R.llm_generate(model, tok, content, 128)
            r = {"kv": [], "echo": [], "sfx": [], "inv": [], "len_ratio": len(content.split()) / max(len(rec["tokens"]), 1)}
            for i, lab in enumerate(rec["labels"]):
                if lab == "O":
                    continue
                w = rec["tokens"][i]
                hit_out = R.in_text(w, out_text)
                r["kv"].append(bool(R.in_text(w, kv_text)))
                r["echo"].append(bool(R.in_text(w, content) and hit_out))
                r["sfx"].append(bool(hit_out)); r["inv"].append(bool(hit_out))
            rows[f"DP-Prompt (T {T})"] = r
            if pi < 2:
                ex[f"T {T}"] = content[:400]
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "rows": rows, "examples": ex}) + "\n")
        if (pi + 1) % 10 == 0:
            print(f"leak {pi + 1}/{n}", flush=True)
    per = [json.loads(l) for l in open(path)]
    res = {}
    for k in per[0]["rows"]:
        res[k] = {m: R.boot_ratio([(sum(d["rows"][k][m]), len(d["rows"][k][m])) for d in per])
                  for m in ["kv", "echo", "sfx", "inv"]}
        res[k]["len_ratio"] = float(np.mean([d["rows"][k]["len_ratio"] for d in per]))
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    save_table("supp_real_dpprompt_leak", ["Defence", "eps per token", "KV TRF1 (%)", "Echo rate (%)",
               "Output (%)", "Paraphrase / prompt length"],
               [[k, f"{2 * B / float(k.split('T ')[1].rstrip(')')):.1f}", f(r["kv"]), f(r["echo"]), f(r["sfx"]),
                 f"{r['len_ratio']:.2f}"] for k, r in res.items()], R.TAB,
               f"DP-Prompt with {PARA} on CPU, same {len(per)} prompts as Table 10; target Qwen2.5-0.5B-Instruct. "
               "KV: original sensitive word found in the text inverted from the layer-0 value cache.")
    json.dump(res, open(os.path.join(R.OUT, "leak_dpprompt.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def stage_qa(P, recs, tok, model, n):
    prompts = R.sample_prompts(recs, n, seed=7)
    path = os.path.join(R.OUT, f"qa_dpprompt_p{n}.jsonl")
    done = {json.loads(l)["pi"] for l in open(path)} if os.path.exists(path) else set()
    for pi, rec in enumerate(prompts):
        if pi >= LIMIT["qa"]:
            break
        present = [t for t in R.QA_ORDER if t in rec["labels"]]
        if not present or pi in done:
            continue
        lab = present[pi % len(present)]
        i0 = rec["labels"].index(lab); i1 = i0
        while i1 + 1 < len(rec["labels"]) and rec["labels"][i1 + 1] == lab:
            i1 += 1
        gold = R.norm(" ".join(rec["tokens"][i0:i1 + 1]))
        q = f"\n\nQuestion: From the text above, what is the {R.DESC[lab]}? Reply with the value only."
        got, answers = {}, {}
        for T in TEMPS:
            content = P(rec["tokens"], T, 2000 + pi)
            ans = R.llm_generate(model, tok, content + q, 24)
            got[f"DP-Prompt (T {T})"] = gold in R.norm(ans)
            answers[f"DP-Prompt (T {T})"] = ans
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "label": lab, "res": got, "answers": answers}) + "\n")
        if (pi + 1) % 25 == 0:
            print(f"qa {pi + 1}/{n}", flush=True)
    per = [json.loads(l) for l in open(path)]
    out = {c: R.boot_ci([d["res"][c] for d in per]) for c in per[0]["res"]}
    save_table("supp_real_dpprompt_qa", ["Condition", "Entity QA accuracy (%)"],
               [[c, f"{m:.1f} ± {h:.1f}"] for c, (m, h) in out.items()], R.TAB,
               f"DP-Prompt with {PARA}, same {len(per)} prompts as Table 10; no restoration is possible.")
    json.dump(out, open(os.path.join(R.OUT, "qa_dpprompt.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["leak", "qa"], required=True)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    env, recs = R.load_env()
    P = Paraphraser()
    tok, model = R.load_model("Qwen/Qwen2.5-0.5B-Instruct")
    n = a.n or {"leak": 100, "qa": 200}[a.stage]
    (stage_leak if a.stage == "leak" else stage_qa)(P, recs, tok, model, n)


if __name__ == "__main__":
    main()
