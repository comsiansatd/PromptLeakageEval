# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Stage 1a: sensitive-token detector, sigma_t = alpha * p_ner + beta * r_t (Eq. 1).

The Our pipeline design allows a transformer detector (e.g. a fine-tuned DistilBERT).
The default used for every result in the paper is a light, CPU-only token classifier (logistic regression on
hashed contextual features) so the package runs anywhere. It is trained on the
English training split only, which produces the paper's
multilingual result: recall falls on languages the detector was not trained
on. ``promptleak.hf`` contains an optional DistilBERT fine-tuning path.
"""
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

STRUCT = [
    re.compile(r"^\d{4,}$"),                 # long digit groups (NHS, card, account, phone)
    re.compile(r"^\d{1,2}$"),                # date parts (checked with context below)
    re.compile(r"^[A-Z]{1,2}\d{1,2}[A-Z]?$"),  # postcode outward code
    re.compile(r"^\d[A-Z]{2}$"),             # postcode inward code
]


def shape(t):
    s = re.sub(r"[A-Z]", "X", t)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1{2,}", r"\1\1", s)


def regex_flags(tokens):
    n = len(tokens)
    r = np.zeros(n, dtype=np.float32)
    for i, t in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        nxt = tokens[i + 1] if i + 1 < n else ""
        if STRUCT[0].match(t) or STRUCT[2].match(t) or STRUCT[3].match(t):
            r[i] = 1
        elif STRUCT[1].match(t) and ("/" in (prev, nxt) or "-" in (prev, nxt)):
            r[i] = 1
        elif "@" in (prev, nxt) or (nxt == "." and i + 2 < n and tokens[i + 2] == "test"):
            r[i] = 1
    return r


def _feats(tokens, i):
    t = tokens[i]
    f = {"w=" + t.lower(): 1, "sh=" + shape(t): 1, "p2=" + t[:2]: 1, "s3=" + t[-3:].lower(): 1,
         "len=" + str(min(len(t), 12)): 1, "cap": float(t[:1].isupper()), "dig": float(t.isdigit())}
    for o in (-2, -1, 1, 2):
        j = i + o
        w = tokens[j].lower() if 0 <= j < len(tokens) else "<pad>"
        f[f"c{o}={w}"] = 1
        if 0 <= j < len(tokens):
            f[f"cs{o}={shape(tokens[j])}"] = 1
    return f


class Detector:
    def __init__(self, alpha=0.7, beta=0.3, tau=0.35, n_features=2 ** 18, seed=0):
        self.alpha, self.beta, self.tau = alpha, beta, tau
        self.h = FeatureHasher(n_features=n_features, input_type="dict")
        self.clf = LogisticRegression(max_iter=300, C=1.0, random_state=seed)

    def fit(self, records, max_neg_per_prompt=40, seed=0):
        rng = np.random.default_rng(seed)
        X, y = [], []
        for r in records:
            toks, labs = r["tokens"], r["labels"]
            pos = [i for i, l in enumerate(labs) if l != "O"]
            neg = [i for i, l in enumerate(labs) if l == "O"]
            if len(neg) > max_neg_per_prompt:
                neg = list(rng.choice(neg, max_neg_per_prompt, replace=False))
            for i in pos + neg:
                X.append(_feats(toks, i))
                y.append(int(labs[i] != "O"))
        self.clf.fit(self.h.transform(X), np.array(y))
        return self

    def p_ner(self, tokens):
        X = self.h.transform([_feats(tokens, i) for i in range(len(tokens))])
        return self.clf.predict_proba(X)[:, 1].astype(np.float32)

    def score(self, tokens):
        """Return (mask m, sigma)."""
        sigma = self.alpha * self.p_ner(tokens) + self.beta * regex_flags(tokens)
        return (sigma > self.tau), sigma


def recall_precision(det, records):
    tp = fp = fn = 0
    for r in records:
        m, _ = det.score(r["tokens"])
        g = np.array([l != "O" for l in r["labels"]])
        tp += int((m & g).sum()); fp += int((m & ~g).sum()); fn += int((~m & g).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return rec, prec
