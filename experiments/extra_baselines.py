# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Two further word-level DP baselines on the real model, run on the same prompts and seeds as Table 10.

SanText+  (Yue et al., Findings of ACL 2021). Following the authors' code (github.com/xiangyue9607/SanText):
          the rarest w = 50% of the vocabulary (by training-corpus frequency) are sensitive; a sensitive word
          is always replaced and a non-sensitive word with probability p = 0.2; the replacement is drawn from
          the sensitive words with P(y | x) proportional to exp(-eps * ||E(x) - E(y)|| / 2).
CusText+  (Chen et al., Findings of ACL 2023). Following the authors' code (github.com/sai4july/CusText),
          conservative mapping: words are taken in order of frequency; each word not yet assigned forms a
          group with its K = 20 nearest unassigned words; within a group, P(y | x) is proportional to
          exp(eps * s / 2) with s the min-max-normalised negative distance; stopwords are kept ("+").

Both use the package's word vocabulary and embeddings, as the other baselines do. The attacker knows the
mechanism, the budget and the attacker prior and returns the MAP original, exactly as for InferDPT-style.
The unit-norm embeddings have smaller distances than the GloVe vectors SanText was designed for, so SanText+
is run at eps = 1.5 (as every other method) and at eps = 15, where its near-neighbour preference is comparable
to GloVe at eps of about 2. CusText normalises distances within each group, so its eps is scale-free.

    EXTRA_LEAK_LIMIT=50 python experiments/extra_baselines.py --stage leak   # first 50 Table 10 prompts
    EXTRA_QA_LIMIT=100 python experiments/extra_baselines.py --stage qa     # first 100 Table 10 QA prompts
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_llm as R                                             # noqa: E402
from promptleak.report import save_table                         # noqa: E402

K_CUS = 20
# the first LIMIT prompts of the Table 10 samples (same prompts and seeds, so results pair with Table 10)
LIMIT = {"leak": int(os.environ.get("EXTRA_LEAK_LIMIT", 100)), "qa": int(os.environ.get("EXTRA_QA_LIMIT", 200))}


class Mechanisms:
    def __init__(self, env, recs, w=0.5, p=0.2):
        self.env, self.v = env, env.v
        freq = Counter(t for r in recs if r["split"] == "train" for t in r["tokens"])
        self.freq = np.array([freq.get(t, 0) for t in self.v.itos], dtype=np.int64)
        order = np.argsort(-self.freq, kind="stable")              # most frequent first
        n_s = int(w * len(order))
        self.S = np.sort(order[-n_s:])                              # rarest half: sensitive
        self.is_s = np.zeros(len(order), bool); self.is_s[self.S] = True
        self.p = p
        self.ES = self.v.E[self.S].astype(np.float64)
        self._row = {}
        self._build_cus(order)
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        self.stop = np.array([t.lower() in ENGLISH_STOP_WORDS for t in self.v.itos])

    # ---------------------------------------------------------------- SanText+
    def san_row(self, x, eps):
        d = np.sqrt(np.maximum(((self.ES - self.v.E[x]) ** 2).sum(1), 0))
        z = -eps * d / 2; z -= z.max(); q = np.exp(z)
        return q / q.sum()

    def san_logZ(self, xs, eps):
        """log of sum_y exp(-eps d(x, y) / 2) over sensitive y, cached per (x, eps)."""
        miss = [int(x) for x in xs if (int(x), eps) not in self._row]
        for a in range(0, len(miss), 16):
            ch = np.array(miss[a:a + 16])
            D = np.sqrt(np.maximum(((self.v.E[ch].astype(np.float64)[:, None, :] - self.ES[None]) ** 2).sum(-1), 0))
            z = -eps * D / 2; m = z.max(1, keepdims=True)
            lz = (m[:, 0] + np.log(np.exp(z - m).sum(1)))
            for x, v in zip(ch, lz):
                self._row[(int(x), eps)] = float(v)
        return np.array([self._row[(int(x), eps)] for x in xs])

    def san_sample(self, x, eps, rng):
        if self.is_s[x] or rng.random() <= self.p:
            return int(self.S[rng.choice(len(self.S), p=self.san_row(x, eps))])
        return int(x)

    def san_lik(self, y, cands, eps):
        """P(y | x) for each candidate original x."""
        j = np.searchsorted(self.S, y)
        in_s = j < len(self.S) and self.S[j] == y
        cands = np.asarray(cands)
        out = np.zeros(len(cands))
        if in_s:
            d = np.sqrt(np.maximum(((self.v.E[cands].astype(np.float64) - self.v.E[y]) ** 2).sum(1), 0))
            pr = np.where(self.is_s[cands], 1.0, self.p)
            out = pr * np.exp(-eps * d / 2 - self.san_logZ(cands, eps))
        out = out + np.where((~self.is_s[cands]) & (cands == y), 1 - self.p, 0.0)
        return out

    # ---------------------------------------------------------------- CusText+
    def _build_cus(self, order):
        E = self.v.E.astype(np.float64)
        free = np.ones(len(order), bool)
        self.grp = np.full(len(order), -1, np.int64)
        self.groups, self.gP = [], []
        for x in order:
            if not free[x]:
                continue
            idx = np.where(free)[0]
            d = np.sqrt(np.maximum(((E[idx] - E[x]) ** 2).sum(1), 0))
            members = idx[np.argsort(d, kind="stable")[:K_CUS]]
            free[members] = False
            g = len(self.groups)
            self.groups.append(members); self.grp[members] = g
            Em = E[members]
            D = np.sqrt(np.maximum(((Em[:, None] - Em[None]) ** 2).sum(-1), 0))
            self.gP.append(D)

    def cus_probs(self, x, eps):
        g = self.grp[x]; members = self.groups[g]
        d = self.gP[g][int(np.where(members == x)[0][0])]
        rng_ = d.max() - d.min()
        s = -(d - d.min()) / rng_ if rng_ > 0 else np.zeros_like(d)
        q = np.exp(eps * s / 2)
        return members, q / q.sum()

    def cus_sample(self, x, eps, rng):
        if self.stop[x]:
            return int(x)
        members, q = self.cus_probs(x, eps)
        return int(members[rng.choice(len(members), p=q)])


CONFIGS = {"SanText+ (eps 1.5)": ("san", 1.5), "SanText+ (eps 15)": ("san", 15.0), "CusText+": ("cus", 1.5)}


def sanitise(M, rec, name, rng):
    kind, eps = CONFIGS[name]
    ids = M.v.ids(rec["tokens"])
    out = [M.san_sample(x, eps, rng) if kind == "san" else M.cus_sample(x, eps, rng) for x in ids]
    words = [M.v.itos[y] for y in out]
    restore = {}
    for w, o in zip(words, rec["tokens"]):
        if w != o:
            restore.setdefault(w, o)
    return words, ids, np.array(out), restore


def invert(M, name, label, y):
    """MAP original from an observed word, using the attacker prior for the label."""
    kind, eps = CONFIGS[name]
    if y < 0:
        return M.env.prior_map.get(label, -1)
    cnt = M.env.prior_counts.get(label, {})
    if kind == "cus":
        if M.stop[y]:
            return int(y)
        members = M.groups[M.grp[y]]
        prior = np.array([cnt.get(int(m), 0) for m in members], float) + 0.1
        lik = np.array([dict(zip(*M.cus_probs(int(m), eps))).get(int(y), 0.0) if not M.stop[m] else float(m == y)
                        for m in members])
        return int(members[int(np.argmax(prior * lik))])
    cands = np.array(sorted(set(int(c) for c in cnt) | {int(y)}), dtype=np.int64)
    prior = np.array([cnt.get(int(c), 0) for c in cands], float) + 0.1
    lik = M.san_lik(int(y), cands, eps)
    return int(cands[int(np.argmax(prior * lik))])


def stage_leak(M, recs, tok, model, n):
    V, VV = R.value_table(model)
    prompts = R.sample_prompts(recs, n, seed=42)
    path = os.path.join(R.OUT, f"leak_extra_p{n}.jsonl")
    done = {json.loads(l)["pi"] for l in open(path)} if os.path.exists(path) else set()
    for pi, rec in enumerate(prompts):
        if pi >= LIMIT.get("leak", n):
            break
        if pi in done:
            continue
        rows = {}
        for name in CONFIGS:
            rng = np.random.default_rng(1000 + pi)
            words, ids, out, _ = sanitise(M, rec, name, rng)
            content = " ".join(words)
            text, start = R.chat_ids(tok, content)
            enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0].tolist()
            rec_ids = R.kv_invert(V, VV, R.kv_values(model, enc["input_ids"]))
            ok_tok = [tok.decode([int(a)]) == tok.decode([int(b)]) for a, b in zip(rec_ids, enc["input_ids"][0])]
            spans, c = [], start
            for w in words:
                spans.append((c, c + len(w))); c += len(w) + 1
            out_text = R.llm_generate(model, tok, content, 128)
            r = {"kv_tok": float(np.mean(ok_tok)), "kv": [], "echo": [], "sfx": [], "inv": []}
            for i, lab in enumerate(rec["labels"]):
                if lab == "O":
                    continue
                a, b = spans[i]
                kv_ok = all(ok_tok[j] for j, (s, e) in enumerate(offs) if e > a and s < b)
                gold, y = int(ids[i]), int(out[i])
                r["kv"].append(bool((invert(M, name, lab, y) if kv_ok else -1) == gold))
                echoed = R.in_text(words[i], out_text)
                r["echo"].append(bool(echoed))
                r["sfx"].append(bool(R.in_text(rec["tokens"][i], out_text)))
                g2 = invert(M, name, lab, y) if echoed else M.env.prior_map.get(lab, -1)
                r["inv"].append(bool(g2 == gold))
            rows[name] = r
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "rows": rows}) + "\n")
        if (pi + 1) % 10 == 0:
            print(f"leak {pi + 1}/{n}", flush=True)
    per = [json.loads(l) for l in open(path)]
    res = {}
    for k in CONFIGS:
        res[k] = {"kv_tok": R.boot_ci([d["rows"][k]["kv_tok"] for d in per])}
        for m in ["kv", "echo", "sfx", "inv"]:
            res[k][m] = R.boot_ratio([(sum(d["rows"][k][m]), len(d["rows"][k][m])) for d in per])
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    save_table("supp_real_extra_baselines_leak", ["Input defence", "KV tokens recovered (%)", "KV TRF1 (%)",
               "Echo rate (%)", "Output, face value (%)", "Output, with inversion (%)"],
               [[k, f(r["kv_tok"]), f(r["kv"]), f(r["echo"]), f(r["sfx"]), f(r["inv"])] for k, r in res.items()],
               R.TAB, f"Qwen2.5-0.5B-Instruct, same {len(per)} prompts and seeds as Table 10; SanText+ and CusText+ "
               "as in the authors' code, attacker knows the mechanism and budget.")
    json.dump(res, open(os.path.join(R.OUT, "leak_extra.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def stage_qa(M, recs, tok, model, n):
    prompts = R.sample_prompts(recs, n, seed=7)
    path = os.path.join(R.OUT, f"qa_extra_p{n}.jsonl")
    done = {json.loads(l)["pi"] for l in open(path)} if os.path.exists(path) else set()
    for pi, rec in enumerate(prompts):
        if pi >= LIMIT.get("qa", n):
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
        for name in CONFIGS:
            rng = np.random.default_rng(2000 + pi)
            words, _, _, mapping = sanitise(M, rec, name, rng)
            ans = R.llm_generate(model, tok, " ".join(words) + q, 24)
            got[name] = gold in R.norm(ans)
            got[name + " + restore"] = gold in R.norm(R.restore_text(ans, mapping))
            answers[name] = ans
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "label": lab, "res": got, "answers": answers}) + "\n")
        if (pi + 1) % 25 == 0:
            print(f"qa {pi + 1}/{n}", flush=True)
    per = [json.loads(l) for l in open(path)]
    keys = list(per[0]["res"])
    out = {c: R.boot_ci([d["res"][c] for d in per]) for c in keys}
    save_table("supp_real_extra_baselines_qa", ["Condition", "Entity QA accuracy (%)"],
               [[c, f"{m:.1f} ± {h:.1f}"] for c, (m, h) in out.items()], R.TAB,
               f"Qwen2.5-0.5B-Instruct, same {len(per)} prompts and seeds as Table 10; restore = client maps "
               "surrogates in the answer back to the originals.")
    json.dump(out, open(os.path.join(R.OUT, "qa_extra.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["leak", "qa"], required=True)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    env, recs = R.load_env()
    M = Mechanisms(env, recs)
    tok, model = R.load_model("Qwen/Qwen2.5-0.5B-Instruct")
    n = a.n or {"leak": 100, "qa": 200}[a.stage]
    (stage_leak if a.stage == "leak" else stage_qa)(M, recs, tok, model, n)


if __name__ == "__main__":
    main()
