# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Detector recall on real text: the Text Anonymization Benchmark (TAB, Pilan et al. 2022, MIT licence).

TAB holds 1,268 English court cases of the European Court of Human Rights with every span that must be
masked to protect the applicant (identifier type DIRECT or QUASI). We use the 127 test documents and the
first annotator. Each detector flags words; a word counts as sensitive if it overlaps a span to be masked.

    git clone https://github.com/NorskRegnesentral/text-anonymization-benchmark  <dir>
    python experiments/tab_detectors.py predict ours     <dir>/echr_test.json   # this package's detector
    python experiments/tab_detectors.py predict gliner   <dir>/echr_test.json   # GLiNER PII model (separate env)
    python experiments/tab_detectors.py predict presidio <dir>/echr_test.json   # Microsoft Presidio (separate env)
    python experiments/tab_detectors.py score <dir>/echr_test.json             # writes supp_tab_detectors

GLiNER and Presidio need packages that clash with the real-model environment; see requirements-real.txt.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "real_llm")
WORD = re.compile(r"\w+(?:[-'/.,:]\w+)*|[^\w\s]")
TYPES = ["PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC"]
GLINER_MODEL = "urchade/gliner_multi_pii-v1"
GLINER_LABELS = ["person", "location", "address", "organization", "date", "date of birth", "id number",
                 "case number", "phone number", "email", "nationality", "ethnicity", "occupation", "amount of money"]


def words(text):
    return [(m.group(), m.start(), m.end()) for m in WORD.finditer(text)]


def gold(doc):
    ann = doc["annotations"][sorted(doc["annotations"])[0]]["entity_mentions"]
    spans = [(m["start_offset"], m["end_offset"], m["entity_type"]) for m in ann
             if m["identifier_type"] in ("DIRECT", "QUASI")]
    lab = []
    for _, s, e in words(doc["text"]):
        t = next((ty for a, b, ty in spans if s < b and e > a), "O")
        lab.append(t)
    return lab


def chunks(ws, size):
    for i in range(0, len(ws), size):
        yield i, ws[i:i + size]


def predict_ours(docs):
    sys.path.insert(0, ROOT)
    import pickle
    _, det = pickle.load(open(os.path.join(ROOT, "data", "env.pkl"), "rb"))
    out = {}
    for d in docs:
        ws = words(d["text"]); flag = np.zeros(len(ws), dtype=bool)
        for i, ch in chunks(ws, 200):
            mask, _ = det.score([w for w, _, _ in ch])
            flag[i:i + len(ch)] = mask
        out[d["doc_id"]] = np.where(flag)[0].tolist()
    return out


def spans_to_words(ws, spans):
    idx = set()
    for a, b in spans:
        for k, (_, s, e) in enumerate(ws):
            if s < b and e > a:
                idx.add(k)
    return sorted(idx)


def predict_gliner(docs):
    from gliner import GLiNER
    model = GLiNER.from_pretrained(GLINER_MODEL)
    out = {}
    for n, d in enumerate(docs):
        ws = words(d["text"]); spans = []
        for i, ch in chunks(ws, 250):
            a, b = ch[0][1], ch[-1][2]
            for ent in model.predict_entities(d["text"][a:b], GLINER_LABELS, threshold=0.5):
                spans.append((a + ent["start"], a + ent["end"]))
        out[d["doc_id"]] = spans_to_words(ws, spans)
        if (n + 1) % 10 == 0:
            print(f"gliner {n + 1}/{len(docs)}", flush=True)
    return out


def predict_presidio(docs):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                               "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine()
    an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    out = {}
    for d in docs:
        ws = words(d["text"])
        res = an.analyze(text=d["text"], language="en")
        out[d["doc_id"]] = spans_to_words(ws, [(r.start, r.end) for r in res if r.score >= 0.5])
    return out


def score(docs):
    names = [n for n in ["ours", "gliner", "presidio"] if os.path.exists(os.path.join(OUT, f"tab_pred_{n}.json"))]
    G = {d["doc_id"]: gold(d) for d in docs}
    rows = []
    rng = np.random.default_rng(0)
    for n in names:
        P = json.load(open(os.path.join(OUT, f"tab_pred_{n}.json")))
        per_type = defaultdict(lambda: [0, 0]); tp = fp = 0; per_doc = []
        for did, lab in G.items():
            fl = set(P.get(did, []))
            hit = tot = 0
            for k, t in enumerate(lab):
                if t != "O":
                    per_type[t][1] += 1; tot += 1
                    if k in fl:
                        per_type[t][0] += 1; hit += 1
            tp += sum(1 for k in fl if lab[k] != "O"); fp += sum(1 for k in fl if lab[k] == "O")
            per_doc.append((hit, tot))
        per_doc = np.array(per_doc, dtype=float)
        bs = [per_doc[i, 0].sum() / per_doc[i, 1].sum()
              for i in (rng.integers(0, len(per_doc), len(per_doc)) for _ in range(2000))]
        rec = per_doc[:, 0].sum() / per_doc[:, 1].sum()
        rows.append([{"ours": "This paper's detector (trained on synthetic prompts)",
                      "gliner": f"GLiNER PII ({GLINER_MODEL})", "presidio": "Microsoft Presidio (spaCy en_core_web_sm)"}[n],
                     f"{100 * rec:.1f} [{100 * np.percentile(bs, 2.5):.1f}, {100 * np.percentile(bs, 97.5):.1f}]",
                     f"{100 * tp / max(tp + fp, 1):.1f}"]
                    + [f"{100 * per_type[t][0] / max(per_type[t][1], 1):.1f}" for t in TYPES])
    sys.path.insert(0, ROOT)
    from promptleak.report import save_table
    n_tok = defaultdict(int)
    for lab in G.values():
        for t in lab:
            n_tok[t] += 1
    save_table("supp_tab_detectors", ["Detector", "Recall (%) [95% CI, docs]", "Precision (%)"] +
               [f"{t} ({n_tok[t]})" for t in TYPES], rows, os.path.join(ROOT, "outputs", "tables"),
               f"Word-level recall on the {len(docs)} TAB test documents (first annotator), for words in spans that must be "
               "masked (DIRECT or QUASI identifiers); per-type recall with the number of such words in brackets.")
    print(rows)


if __name__ == "__main__":
    what = sys.argv[1]
    docs = json.load(open(sys.argv[-1]))
    if what == "predict":
        name = sys.argv[2]
        P = {"ours": predict_ours, "gliner": predict_gliner, "presidio": predict_presidio}[name](docs)
        os.makedirs(OUT, exist_ok=True)
        json.dump(P, open(os.path.join(OUT, f"tab_pred_{name}.json"), "w"))
        print(name, "done", sum(len(v) for v in P.values()), "flagged words")
    else:
        score(docs)
