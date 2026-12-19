# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Real-benchmark utility (paper Section 5.7) on a device with a Hugging Face model.

NOT run in the default pipeline and not tested in the build environment (no
model weights there). It sanitises each benchmark prompt with the Our pipeline
privacy layer (cells built from the model's own input embeddings), runs greedy
decoding, and scores MMLU accuracy and GSM8K exact match, unprotected vs
Our pipeline.

    pip install torch transformers accelerate datasets
    python experiments/hf_utility.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --n 200
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from promptleak.config import DEFAULT, SEEDS                    # noqa: E402
from promptleak.data.corpus import generate, tokenize           # noqa: E402
from promptleak.detector import Detector                        # noqa: E402
from promptleak.hf import HFRunner, hf_embed_fn                 # noqa: E402
from promptleak.privacy import fragment, schedule, substitute   # noqa: E402
from promptleak.report import ci95, fmt, save_table             # noqa: E402
from promptleak.vocab import Vocab                              # noqa: E402


def mmlu_items(n):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0).select(range(n))
    for r in ds:
        q = r["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
        yield q + "\nAnswer with the letter only.\nAnswer:", "ABCD"[r["answer"]]


def gsm8k_items(n):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(n))
    for r in ds:
        yield r["question"] + "\nGive only the final number.\nAnswer:", r["answer"].split("####")[-1].strip().replace(",", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--eps", type=float, default=DEFAULT.epsilon)
    a = ap.parse_args()
    runner = HFRunner(a.model)
    items = {"MMLU": list(mmlu_items(a.n)), "GSM8K": list(gsm8k_items(a.n))}
    words = [w for it in items.values() for q, _ in it for w in tokenize(q)]
    det_train = [r for r in generate(6000, seed=99) if r["lang"] == "en" and r["template"].endswith("-0")]
    words += [t for r in det_train for t in r["tokens"]]
    vocab = Vocab(words, d=runner.d, cell_size=DEFAULT.cell_size, embed_fn=hf_embed_fn(runner))
    det = Detector(DEFAULT.alpha, DEFAULT.beta, DEFAULT.tau_sigma).fit(det_train)
    rows = []
    for bench, its in items.items():
        res = {"Unprotected": [], "Our pipeline": []}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for cond in res:
                correct = []
                for q, gold in its:
                    toks = tokenize(q)
                    if cond == "Our pipeline":
                        m, s = det.score(toks)
                        ids = vocab.ids(toks)
                        x = substitute(ids, m, schedule(s, m, a.eps, DEFAULT.t_sch), vocab, rng,
                                       fragment(s, DEFAULT.l_frag, DEFAULT.lambda_co, DEFAULT.tau_sigma))
                        q = " ".join(vocab.itos[i] for i in x)
                    out, _ = runner.generate(q, max_new_tokens=8 if bench == "MMLU" else 256)
                    if bench == "MMLU":
                        correct.append(float(out.strip()[:1].upper() == gold))
                    else:
                        nums = re.findall(r"-?\d+(?:\.\d+)?", out.replace(",", ""))
                        correct.append(float(bool(nums) and nums[-1] == gold))
                res[cond].append(100 * np.mean(correct))
                if cond == "Unprotected" and seed != SEEDS[0]:
                    res[cond][-1] = res[cond][0]  # greedy decoding is deterministic without sanitisation
        rows.append([bench, fmt(*ci95(res["Unprotected"])), fmt(*ci95(res["Our pipeline"]))])
    save_table("supp_utility_hf", ["Benchmark", "Unprotected", "Our pipeline"], rows, "outputs/tables",
               f"Utility of {a.model}, eps={a.eps}, {a.n} items per benchmark, {len(SEEDS)} seeds.")
    print(rows)


if __name__ == "__main__":
    main()
