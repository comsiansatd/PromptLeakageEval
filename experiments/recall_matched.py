# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""The main simulation at the detector recall measured on real text.

    python experiments/recall_matched.py

The package detector finds about 87% of sensitive tokens on the synthetic prompts but 58.0% of the words that
must be masked on real court text (TAB), and Presidio and GLiNER about 80% there. This script reruns the six
attacks with the package detector's true positives removed at random (fixed seed per prompt) until recall on the
evaluated prompts equals 80% and 58%. False positives are kept, so precision falls slightly. Same five seeds and
600 English test prompts per seed as Table 5. InferDPT-style perturbs every token and does not use the detector,
so it is run once, at the default.
"""
import hashlib
import os
import platform
import sys

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TAB = os.path.join(ROOT, "outputs", "tables")
TARGETS = [80.0, 58.0]


def main():
    from dataclasses import replace
    import experiments.revision as RV
    import experiments.review3 as R3
    from promptleak.config import DEFAULT, SIM, SEEDS
    from promptleak.data.corpus import generate
    from promptleak.report import save_table
    from promptleak.simulation import ATTACKS, Defence, Env, promptleak

    env, recs, en, mon = R3.setup()
    need = sorted({int(i) for s in SEEDS for i in RV.sample(en, s, RV.N_EVAL)})
    gold = {recs[i]["id"]: np.array([l != "O" for l in recs[i]["labels"]]) for i in need}
    base = {recs[i]["id"]: env.det.score(recs[i]["tokens"]) for i in need}
    tp = sum(int((gold[k] & np.asarray(m, bool)).sum()) for k, (m, _) in base.items())
    pos = sum(int(g.sum()) for g in gold.values())
    base_recall = 100 * tp / pos
    print(f"package detector recall on the evaluated prompts: {base_recall:.1f}%", flush=True)

    def make_env(target):
        keep = target / base_recall
        cache = {}
        for k, (m, sc) in base.items():
            m = np.asarray(m, bool).copy(); sc = np.asarray(sc, float).copy()
            rng = np.random.default_rng(int(hashlib.sha256(f"{k}-{target}".encode()).hexdigest()[:8], 16))
            drop = gold[k] & m & (rng.random(len(m)) > keep)
            m[drop] = False; sc[drop] = 0.0
            cache[k] = (m, sc)

        class RecallEnv(Env):
            def detect(self, rec):
                k = rec["id"]
                if k not in self._det_cache:
                    self._det_cache[k] = cache[k] if k in cache else self.det.score(rec["tokens"])
                return self._det_cache[k]

        e = RecallEnv(env.v, env.det, DEFAULT, SIM, generate(4000, seed=31337))
        tp_ = sum(int((gold[k] & c[0]).sum()) for k, c in cache.items())
        fp_ = sum(int((~gold[k] & c[0]).sum()) for k, c in cache.items())
        return e, 100 * tp_ / pos, 100 * tp_ / max(tp_ + fp_, 1)

    full = promptleak(RV.SP, rho=SIM.rho_overrun)
    emu = replace(promptleak("Our pipeline (emulated, no isolation)", rho=SIM.rho_overrun), tee="emulated")
    red = replace(full, name="Redaction + TEE and slot", input_mech="redact")
    spec = [(RV.SP, full, DEFAULT.epsilon), (emu.name, emu, DEFAULT.epsilon), (red.name, red, DEFAULT.epsilon)]
    rows = []
    levels = [("Package detector", env, base_recall, None)]
    for t in TARGETS:
        e, r_, p_ = make_env(t)
        levels.append((f"Recall {t:.0f}%", e, r_, p_))
    for tag, e, r_, p_ in levels:
        res = RV.run(e, recs, spec, en, mon)
        lab = f"{tag} (recall {r_:.1f}%" + (f", precision {p_:.1f}%)" if p_ is not None else ")")
        for key, _, _ in spec:
            rows.append([lab] + RV.row(key, res[key]))
        print(lab, {k: round(float(np.mean(res[k]["Mean"])), 1) for k, _, _ in spec}, flush=True)
    idp = Defence("InferDPT-style", input_mech="inferdpt")
    res = RV.run(env, recs, [("InferDPT-style", idp, DEFAULT.epsilon)], en, mon)
    rows.append(["Does not use the detector"] + RV.row("InferDPT-style", res["InferDPT-style"]))
    print("InferDPT-style", round(float(np.mean(res["InferDPT-style"]["Mean"])), 1), flush=True)
    save_table("supp_recall_matched", ["Detector", "Defence"] + ATTACKS + ["Mean"], rows, TAB,
               f"TRF1 (%) with the package detector's recall lowered to the values measured on real text (TAB): "
               f"true positives removed at random, false positives kept; mean ± 95% CI (t) over {len(SEEDS)} seeds, "
               f"{RV.N_EVAL} English test prompts per seed.")


if __name__ == "__main__":
    main()
