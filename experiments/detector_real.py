# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""The English detector on real text: Few-NERD (Wikipedia, CC BY-SA 4.0), supervised test split.

Few-NERD annotates people and places but not dates, numbers or contact details, so this measures
recall on person and location tokens in real prose, and the rate at which the detector flags
tokens that carry no annotation (an upper bound on its false-positive rate, since some of these
are dates or numbers that a privacy filter may legitimately flag).

    pip install datasets
    python experiments/run_all.py --quick          # once, to build data/env.pkl
    python experiments/detector_real.py --n 3000
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import json
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.report import save_table   # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
OUT = os.path.join(ROOT, "outputs", "real_llm")


def boot(per_sentence, n=1000, seed=0):
    """Ratio estimate sum(hits)/sum(total) with a sentence-level bootstrap 95% half-width."""
    a = np.array(per_sentence, dtype=float)
    keep = a[:, 1] > 0
    if not keep.any():
        return float("nan"), float("nan"), 0
    r = np.random.default_rng(seed)
    est = a[:, 0].sum() / a[:, 1].sum()
    bs = []
    for _ in range(n):
        s = a[r.integers(0, len(a), len(a))]
        bs.append(s[:, 0].sum() / max(s[:, 1].sum(), 1))
    return 100 * est, 100 * (np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2, int(a[:, 1].sum())


def main():
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    _, det = pickle.load(open(os.path.join(ROOT, "data", "env.pkl"), "rb"))
    ds = load_dataset("DFKI-SLT/few-nerd", "supervised", split="test")
    names = ds.features["ner_tags"].feature.names
    per, loc = names.index("person"), names.index("location")
    stats = {"person": [], "location": [], "unannotated": [], "precision": []}
    for ex in ds.select(range(min(a.n, len(ds)))):
        toks, tags = ex["tokens"], ex["ner_tags"]
        mask, _ = det.score(toks)
        mask = np.asarray(mask, dtype=bool)
        tags = np.asarray(tags)
        stats["person"].append((int((mask & (tags == per)).sum()), int((tags == per).sum())))
        stats["location"].append((int((mask & (tags == loc)).sum()), int((tags == loc).sum())))
        stats["unannotated"].append((int((mask & (tags == 0)).sum()), int((tags == 0).sum())))
        stats["precision"].append((int((mask & ((tags == per) | (tags == loc))).sum()), int(mask.sum())))
    res = {k: boot(v) for k, v in stats.items()}
    json.dump({"n_sentences": min(a.n, len(ds)), "results": res}, open(os.path.join(OUT, "detector_real.json"), "w"), indent=1)
    f = lambda k: f"{res[k][0]:.1f} ± {res[k][1]:.1f}"
    save_table("supp_real_detector", ["Quantity", "Value (%)", "Tokens"], [
        ["Recall on person tokens", f("person"), res["person"][2]],
        ["Recall on location tokens", f("location"), res["location"][2]],
        ["Flag rate on unannotated tokens", f("unannotated"), res["unannotated"][2]],
        ["Flagged tokens that are persons or locations", f("precision"), res["precision"][2]]], TAB,
        f"English detector (trained on the synthetic corpus) on {min(a.n, len(ds))} sentences of the Few-NERD test split "
        "(real Wikipedia text); ratio over tokens with a sentence-level bootstrap 95% half-width.")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
