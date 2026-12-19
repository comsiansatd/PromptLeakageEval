# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""The main simulation with GLiNER (urchade/gliner_multi_pii-v1) in place of the package's detector.

Stage 1 (needs gliner, in its own environment; see requirements-real.txt):
    python experiments/gliner_pipeline.py predict     # GLiNER on every prompt the simulation evaluates
Stage 2 (main environment):
    python experiments/gliner_pipeline.py run         # six attacks, five seeds, 600 prompts each

GLiNER is zero-shot: it is given a plain-English name for each identifier type ("person" for first names and
surnames, the label it was trained with; "first name" and "last name" found only 3% of them) and flags the words
inside any predicted span (threshold 0.5). The span score is used as the risk score sigma that sets the
per-token budget, so the budget schedule sees GLiNER's confidence instead of the package detector's.
"""
import argparse
import json
import os
import platform
import sys

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PRED = os.path.join(ROOT, "outputs", "real_llm", "gliner_pipeline_pred.json")
TAB = os.path.join(ROOT, "outputs", "tables")
LABELS = {"FIRST": "person", "LAST": "person", "MED": "medication", "CONDITION": "medical condition",
          "DOB": "date of birth", "POSTCODE": "postcode", "PHONE": "phone number", "EMAIL": "email",
          "TOWN": "city", "STREET": "street address", "SALARY": "salary", "CARD": "credit card number",
          "ACCOUNT": "bank account number", "SORT": "bank sort code", "NHS": "health insurance number",
          "PASSWORD": "password"}
CHUNK = 200


def eval_records():
    from promptleak.config import SEEDS
    from promptleak.data.corpus import generate
    recs = generate(12000, seed=2026)
    en = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en"]
    need = sorted({int(i) for s in SEEDS for i in np.random.default_rng(s).choice(en, size=min(600, len(en)), replace=False)})
    return recs, need


def predict():
    from gliner import GLiNER
    model = GLiNER.from_pretrained("urchade/gliner_multi_pii-v1")
    recs, need = eval_records()
    out = json.load(open(PRED)) if os.path.exists(PRED) else {}
    labels = sorted(set(LABELS.values()))
    for n, i in enumerate(need):
        r = recs[i]
        if r["id"] in out:
            continue
        toks = r["tokens"]; score = np.zeros(len(toks))
        for a in range(0, len(toks), CHUNK):
            ch = toks[a:a + CHUNK]
            starts, c = [], 0
            for w in ch:
                starts.append(c); c += len(w) + 1
            text = " ".join(ch)
            for e in model.predict_entities(text, labels, threshold=0.5):
                for k, s in enumerate(starts):
                    if s < e["end"] and s + len(ch[k]) > e["start"]:
                        score[a + k] = max(score[a + k], float(e["score"]))
        out[r["id"]] = [round(float(x), 3) for x in score]
        if (n + 1) % 100 == 0:
            json.dump(out, open(PRED, "w"))
            print(f"gliner {n + 1}/{len(need)}", flush=True)
    json.dump(out, open(PRED, "w"))
    print("done", len(out))


def run():
    import experiments.run_all as RA
    import experiments.revision as RV
    from dataclasses import replace
    from promptleak.config import DEFAULT, SIM, SEEDS
    from promptleak.data.corpus import generate
    from promptleak.report import save_table
    from promptleak.runtime import evaluate_monitor            # noqa: F401  (setup as in review3)
    from promptleak.simulation import ATTACKS, Defence, Env, promptleak
    import experiments.review3 as R3

    pred = json.load(open(PRED))

    class GlinerEnv(Env):
        def detect(self, rec):
            k = rec["id"]
            if k not in self._det_cache:
                sc = np.array(pred[k]) if k in pred else np.zeros(len(rec["tokens"]))
                self._det_cache[k] = (sc > 0, sc)
            return self._det_cache[k]

    env, recs, en, mon = R3.setup()
    genv = GlinerEnv(env.v, env.det, DEFAULT, SIM, generate(4000, seed=31337))
    full = promptleak(RV.SP, rho=SIM.rho_overrun)
    spec = [(RV.SP, full, DEFAULT.epsilon),
            ("Redaction + TEE and slot", replace(full, name="Redaction + TEE and slot", input_mech="redact"), DEFAULT.epsilon)]
    # detector recall and precision on the evaluated prompts
    tp = fp = fn = 0
    by_id = {r["id"]: r for r in recs}
    for k, sc in pred.items():
        g = np.array([l != "O" for l in by_id[k]["labels"]]); p = np.array(sc) > 0
        tp += int((g & p).sum()); fp += int((~g & p).sum()); fn += int((g & ~p).sum())
    rec_, prec = 100 * tp / (tp + fn), 100 * tp / (tp + fp)
    rows = []
    for tag, e in [("Package detector (default)", env), ("GLiNER PII (zero-shot)", genv)]:
        r = RV.run(e, recs, spec, en, mon)
        for key, _, _ in spec:
            rows.append([tag] + RV.row(key, r[key]))
        print(tag, {k: round(float(np.mean(r[k]["Mean"])), 1) for k, _, _ in spec}, flush=True)
    save_table("supp_gliner_pipeline", ["Detector", "Defence"] + ATTACKS + ["Mean"], rows, TAB,
               f"TRF1 (%) with the package detector and with GLiNER PII as the detector (recall {rec_:.1f}%, "
               f"precision {prec:.1f}% on these {len(pred)} prompts); mean ± 95% CI (t) over {len(SEEDS)} seeds, "
               f"{RV.N_EVAL} prompts per seed.")
    print(f"GLiNER recall {rec_:.1f} precision {prec:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["predict", "run"])
    {"predict": predict, "run": run}[ap.parse_args().what]()
