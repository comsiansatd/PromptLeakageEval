# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Experiments added in response to the third review (deterministic for the stated seeds).

  python experiments/review3.py lhs [--draws 1000 --n 60]   non-uniform channel sensitivity (Latin hypercube)
  python experiments/review3.py prior                       attacker priors that do not come from the generator's
                                                            frequencies (flat over the support; small sample)
  python experiments/review3.py learned                     type-aware cells from a learned type classifier
  python experiments/review3.py cellpred                    per-type leakage predicted from recall and cell
                                                            composition, against the measured values

Writes to outputs/tables (supp_lhs_*, supp_prior_*, table6_learned_cells*, supp_cell_prediction)
and outputs/figures (fig5_channel_sensitivity).
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import csv
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy.stats import spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.run_all as RA                                           # noqa: E402
import experiments.revision as RV                                          # noqa: E402
from promptleak.config import DEFAULT, SIM, SEEDS                          # noqa: E402
from promptleak.report import C, INK, INK2, ci95, fmt, plt, save_table, savefig  # noqa: E402
from promptleak.simulation import ATTACKS, Defence, Env, promptleak, standard_defences  # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
FIG = os.path.join(ROOT, "outputs", "figures")
SP = "Our pipeline (native TEE model)"
OUT_ATT = ["A-Sfx", "A-Inv", "A-Adapt"]
MEM_ATT = ["A-KV", "A-Act"]

# Ranges for the independent draws. Each spans at least the weak-to-strong interval of revision.py; the echo
# rate is widened down to 0.35 because the 0.5B real model echoed 38.5% of sensitive tokens (Table 8).
RANGES = {
    "echo_rate": (0.35, 0.95),
    "inversion_rate": (0.50, 0.97),
    "kv_inversion_rate": (0.60, 1.00),
    "act_noise": (0.15, 0.90),
    "tee_only_window_catch": (0.05, 0.40),
    "timing_hit_gain_ms": (0.50, 3.00),
}
LABEL = {"echo_rate": "Echo rate (A-Sfx)", "inversion_rate": "Inversion rate (A-Inv, A-Adapt)",
         "kv_inversion_rate": "KV inversion rate (A-KV)", "act_noise": "Probe noise (A-Act)",
         "tee_only_window_catch": "Copy-window catch (TEE-only)", "timing_hit_gain_ms": "Cache-hit gain (A-Tim)"}


def setup():
    env, recs, _ = RA.build(False)
    en = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en"]
    from promptleak.runtime import evaluate_monitor
    mon = evaluate_monitor(seed=0, hp=DEFAULT)["detection"]
    return env, recs, en, mon


def lhs(n_draws, rng):
    k = len(RANGES)
    u = np.empty((n_draws, k))
    for j in range(k):
        u[:, j] = (rng.permutation(n_draws) + rng.random(n_draws)) / n_draws
    lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
    return lo + u * (hi - lo)


def _lhs_job(args):
    j, vec, idx, seed = args
    env, recs, defs, mon = G["env"], G["recs"], G["defs"], G["mon"]
    env.sim = replace(SIM, **dict(zip(RANGES, map(float, vec))))
    out = {}
    for d in defs:
        rng = np.random.default_rng(seed)
        acc = {a: [0, 0] for a in ATTACKS}
        for i in idx:
            res = env.attack_record(recs[i], d, rng, DEFAULT.epsilon, monitor_det=mon)
            for a in ATTACKS:
                acc[a][0] += res[a][0]; acc[a][1] += res[a][2]
        out[d.name] = {a: 100 * acc[a][0] / max(acc[a][1], 1) for a in ATTACKS}
    return j, out


G = {}


def run_lhs(n_draws, n_prompts, workers):
    env, recs, en, mon = setup()
    defs = standard_defences(rho_native=SIM.rho_overrun)
    G.update(env=env, recs=recs, defs=defs, mon=mon)
    X = lhs(n_draws, np.random.default_rng(2026))
    # the default ordering, measured on the same prompt samples
    jobs = [(j, X[j], list(np.random.default_rng(10_000 + j).choice(en, n_prompts, replace=False)), 10_000 + j)
            for j in range(n_draws)]
    default_vec = np.array([getattr(SIM, k) for k in RANGES])
    with mp.get_context("fork").Pool(workers) as pool:
        base = pool.map(_lhs_job, [(-1, default_vec, list(np.random.default_rng(7).choice(en, 600, replace=False)), 7)])[0][1]
        res = dict(pool.imap_unordered(_lhs_job, jobs, chunksize=4))
    names = [d.name for d in defs]
    mean = lambda r, atts: float(np.mean([r[a] for a in atts]))
    base_order = [mean(base[n], ATTACKS) for n in names]
    raw, rho, lowest, beat_mean, worse_out, better_mem = [], [], [], [], [], []
    for j in range(n_draws):
        r = res[j]
        m = [mean(r[n], ATTACKS) for n in names]
        rho.append(spearmanr(base_order, m).statistic)
        lowest.append(int(np.argmin(m)) == names.index(SP))
        beat_mean.append(mean(r[SP], ATTACKS) < mean(r["InferDPT-style"], ATTACKS))
        worse_out.append(mean(r[SP], OUT_ATT) > mean(r["InferDPT-style"], OUT_ATT))
        better_mem.append(mean(r[SP], MEM_ATT) < mean(r["InferDPT-style"], MEM_ATT))
        for n in names:
            raw.append([j] + [f"{v:.4f}" for v in X[j]] + [n] + [f"{r[n][a]:.2f}" for a in ATTACKS])
    with open(os.path.join(TAB, "supp_lhs_raw.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["draw"] + list(RANGES) + ["defence"] + ATTACKS); w.writerows(raw)
    rho = np.array(rho)
    share = lambda b: f"{100 * np.mean(b):.1f}"
    rows = [["Spearman rho of the defence ordering with the default setting, median [5th, 95th pct]",
             f"{np.median(rho):.2f} [{np.percentile(rho, 5):.2f}, {np.percentile(rho, 95):.2f}]"],
            ["Draws with rho >= 0.9 (%)", share(rho >= 0.9)],
            ["Draws where Our pipeline (native TEE model) has the lowest six-attack mean (%)", share(lowest)],
            ["Draws where Our pipeline's six-attack mean is below InferDPT-style's (%)", share(beat_mean)],
            ["Draws where Our pipeline leaks more than InferDPT-style on the output attacks (%)", share(worse_out)],
            ["Draws where Our pipeline leaks less than InferDPT-style on the memory attacks (%)", share(better_mem)]]
    save_table("supp_lhs_summary", ["Quantity", "Value"], rows, TAB,
               f"Non-uniform channel sensitivity: {n_draws} Latin-hypercube draws of six channel parameters, each "
               f"varied independently; {n_prompts} English test prompts per draw (new sample per draw).")
    # sensitivity: standardised regression coefficients of each parameter on two outcomes
    Z = (X - X.mean(0)) / X.std(0)
    outcomes = {
        "Our pipeline six-attack mean": np.array([mean(res[j][SP], ATTACKS) for j in range(n_draws)]),
        "Our pipeline minus InferDPT-style (six-attack mean)": np.array(
            [mean(res[j][SP], ATTACKS) - mean(res[j]["InferDPT-style"], ATTACKS) for j in range(n_draws)]),
    }
    src, srows = {}, []
    for name, y in outcomes.items():
        A = np.c_[np.ones(n_draws), Z]
        beta, *_ = np.linalg.lstsq(A, (y - y.mean()) / y.std(), rcond=None)
        r2 = 1 - np.sum((A @ beta - (y - y.mean()) / y.std()) ** 2) / n_draws
        src[name] = beta[1:]
        for k, b in zip(RANGES, beta[1:]):
            srows.append([name, LABEL[k], f"{b:+.3f}"])
        srows.append([name, "R^2 of the linear fit", f"{r2:.3f}"])
    save_table("supp_lhs_sensitivity", ["Outcome", "Parameter", "Standardised coefficient"], srows, TAB,
               "Standardised regression coefficients of each channel parameter over the Latin-hypercube draws.")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    order = np.argsort(np.abs(src["Our pipeline minus InferDPT-style (six-attack mean)"]))
    labs = [LABEL[k] for k in RANGES]
    for ax, (name, b), tag in zip(axs, src.items(), ["(a) Our pipeline, six-attack mean",
                                                      "(b) Our pipeline minus InferDPT-style"]):
        ax.barh(range(len(b)), b[order], color=[C[0] if v >= 0 else C[1] for v in b[order]], height=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(b))); ax.set_yticklabels([labs[i] for i in order], fontsize=8)
        ax.set_xlabel("Standardised coefficient")
        ax.set_title(tag, loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    savefig(fig, "fig5_channel_sensitivity", FIG)
    print("\n".join(f"{a}: {b}" for a, b in rows))


def flat_prior_env(env, attacker, frac=None, seed=0):
    """A copy of env whose prior does not use the generator's value frequencies."""
    e = Env(env.v, env.det, env.hp, env.sim, [])
    cnt = defaultdict(Counter)
    recs = attacker
    if frac is not None:
        recs = list(np.random.default_rng(seed).choice(np.array(attacker, dtype=object),
                                                         size=max(1, int(frac * len(attacker))), replace=False))
    for r in recs:
        for t, l in zip(r["tokens"], r["labels"]):
            if l != "O" and t in env.v.stoi:
                cnt[l][env.v.stoi[t]] += 1
    if frac is None:   # support only: every observed value gets the same weight
        cnt = defaultdict(Counter, {l: Counter({k: 1 for k in c}) for l, c in cnt.items()})
    e.prior_counts = cnt
    e.prior_map = {l: c.most_common(1)[0][0] for l, c in cnt.items()}
    e._det_cache = env._det_cache
    return e


def run_prior():
    env, recs, en, mon = setup()
    from promptleak.data.corpus import generate
    attacker = generate(4000, seed=31337)
    full = promptleak(SP, rho=SIM.rho_overrun)
    spec = [(SP, full, DEFAULT.epsilon),
            ("InferDPT-style", Defence("InferDPT-style", input_mech="inferdpt"), DEFAULT.epsilon),
            ("PrivacyAsst-style", Defence("PrivacyAsst-style", input_mech="privacyasst"), DEFAULT.epsilon),
            ("Redaction + TEE and slot", replace(full, name="Redaction + TEE and slot", input_mech="redact"), DEFAULT.epsilon),
            ("Unprotected", Defence("Unprotected"), DEFAULT.epsilon)]
    rows = []
    for tag, e in [("Generator frequencies (default)", env),
                   ("Flat over the observed values (support only)", flat_prior_env(env, attacker)),
                   ("Frequencies from 5% of the attacker corpus", flat_prior_env(env, attacker, frac=0.05, seed=1))]:
        r = RV.run(e, recs, spec, en, mon)
        for key, _, _ in spec:
            rows.append([tag] + RV.row(key, r[key]))
        print(tag, {k: round(float(np.mean(r[k]["Mean"])), 1) for k, _, _ in spec}, flush=True)
    save_table("supp_prior", ["Attacker prior", "Defence"] + ATTACKS + ["Mean"], rows, TAB,
               f"TRF1 (%) under attacker priors that do not use the generator's value frequencies; mean ± 95% CI (t) "
               f"over {len(SEEDS)} seeds, {RV.N_EVAL} English test prompts per seed.")


def ctx_features(tokens, i):
    """Features of token i in context: its characters (as text) plus its neighbouring words."""
    w = tokens[i]
    prev1 = tokens[i - 1].lower() if i > 0 else "<s>"
    prev2 = tokens[i - 2].lower() if i > 1 else "<s>"
    nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else "</s>"
    shape = "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)[:8]
    return f"{w} || P1={prev1} P2={prev2}_{prev1} N1={nxt} SH={shape} LEN={min(len(w), 12)}"


def run_learned():
    """Type-aware cells whose type labels come from a learned contextual type classifier.

    The classifier is trained on the English training split (token in context -> gold type, 'O' included).
    A vocabulary entry's type is the majority of the classifier's predictions over the entry's occurrences in
    unlabelled text (the attacker-side corpus read without its labels), so no generator label enters the cells.
    """
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    env, recs, en, mon = setup()
    from promptleak.data.corpus import generate, utility_tasks
    attacker = generate(4000, seed=31337)
    det_train = [r for r in generate(6000, seed=99) if r["lang"] == "en" and r["template"].endswith("-0")]
    train = [r for r in recs if r["split"] == "train" and r["lang"] == "en"]
    rng = np.random.default_rng(0)
    X, y = [], []
    for r in train:
        for i, l in enumerate(r["labels"]):
            if l != "O" or rng.random() < 0.15:          # subsample ordinary words
                X.append(ctx_features(r["tokens"], i)); y.append(l)
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2 ** 20, alternate_sign=False, norm="l2")
    clf = LogisticRegression(max_iter=3000, C=4.0).fit(hv.transform(X), y)
    # held-out accuracy on gold sensitive tokens of the English test split
    Xt, yt = [], []
    for i_ in en:
        r = recs[i_]
        for i, l in enumerate(r["labels"]):
            if l != "O":
                Xt.append(ctx_features(r["tokens"], i)); yt.append(l)
    pt = clf.predict(hv.transform(Xt))
    per = defaultdict(lambda: [0, 0])
    for a_, b_ in zip(yt, pt):
        per[a_][0] += int(a_ == b_); per[a_][1] += 1
    acc_rows = [[lab, n, f"{100 * k / n:.1f}"] for lab, (k, n) in sorted(per.items(), key=lambda x: -x[1][1])]
    acc_rows.append(["All sensitive test tokens", len(yt), f"{100 * np.mean(np.array(yt) == pt):.1f}"])
    save_table("table6_learned_type_classifier", ["Gold type", "test tokens", "accuracy (%)"], acc_rows, TAB,
               "Contextual type classifier (characters plus neighbouring words) trained on the English training split, "
               "evaluated on every gold sensitive token of the English test split.")
    # vocabulary types by majority vote over occurrences in unlabelled text
    votes = defaultdict(Counter)
    for r in attacker + det_train:
        if r["lang"] != "en":
            continue
        feats = [ctx_features(r["tokens"], i) for i in range(len(r["tokens"]))]
        for t, p_ in zip(r["tokens"], clf.predict(hv.transform(feats))):
            votes[t][p_] += 1
    toks = [t for r in recs + attacker + det_train for t in r["tokens"]]
    toks += [t for u in utility_tasks(600) for t in u["tokens"]] + [str(i) for i in range(200)]
    lex = {t: (votes[t].most_common(1)[0][0] if t in votes else "O") for t in set(toks)}
    tv = RV.TypedVocab(toks, lex, d=DEFAULT.embed_dim, cell_size=DEFAULT.cell_size)
    tenv = Env(tv, env.det, DEFAULT, SIM, attacker)
    full = promptleak(SP, rho=SIM.rho_overrun)
    r = RV.run(tenv, recs, [(SP, full, DEFAULT.epsilon)], en, mon)
    r0 = RV.run(env, recs, [(SP, full, DEFAULT.epsilon)], en, mon)
    u = RV.utility_mean(tenv, RA.build(False)[2], full, DEFAULT.epsilon)
    rows = [RV.row("Shape cells (default)", r0[SP]), RV.row("Type-aware cells, learned contextual classifier", r[SP])]
    save_table("table6_learned_cells", ["Our pipeline (native TEE model) with"] + ATTACKS + ["Mean"], rows, TAB,
               f"Type-aware cells built from a learned contextual type classifier (no generator labels); {len(tv.cells)} cells. "
               f"TRF1 (%), mean ± 95% CI (t) over {len(SEEDS)} seeds. Proxy utility {u['mean']:.1f}%.")
    bt0, bt1 = RV.by_type(env, recs, full, en, mon), RV.by_type(tenv, recs, full, en, mon)
    c0, c1 = RV.cardinality(env.v, attacker), RV.cardinality(tv, attacker)
    brow = [[lab, f"{c0[lab]:.1f}", f"{c1[lab]:.1f}", f"{bt0[lab]['A-Inv']:.1f}", f"{bt1[lab]['A-Inv']:.1f}"]
            for lab in sorted(bt0, key=lambda l: -bt0[l]["A-Inv"])]
    save_table("table6_learned_cells_by_type", ["Identifier type", "same-type in cell (shape)",
                                                "same-type in cell (learned)", "A-Inv shape", "A-Inv learned"],
               brow, TAB, "Per-type A-Inv TRF1 (%) with shape cells and with learned type-aware cells (seed 42).")
    print(rows); print(acc_rows[-1])


def run_cellpred():
    """Predict per-type A-Inv TRF1 from recall and cell composition alone, and compare with the measurement.

    For a flagged value the mechanism is near uniform within its cell (eps_t ~ 0.2), so the attacker's MAP
    guess is correct with probability at most e^{eps_t} * max_v pi(v | cell, type), where pi is its prior over
    values of the type restricted to the cell. A missed value is read exactly. With inversion rate q and the
    prior-only fallback p0 when the attacker observes nothing:
        TRF1_type ~= r * [q * B_cell + (1 - q) * p0] + (1 - r) * [q + (1 - q) * p0],
    where r is recall and B_cell the mean bound over the type's flagged values.
    """
    env, recs, en, mon = setup()
    full = promptleak(SP, rho=SIM.rho_overrun)
    q = SIM.inversion_rate
    meas = RV.by_type(env, recs, full, en, mon)
    stats = defaultdict(lambda: {"flag": 0, "n": 0, "B": [], "p0": None})
    from promptleak.privacy import schedule
    for i in RV.sample(en, SEEDS[0], RV.N_EVAL):
        r = recs[i]
        ids = env.v.ids(r["tokens"])
        mask, sigma = env.detect(r)
        e_t = schedule(sigma, mask, DEFAULT.epsilon, DEFAULT.t_sch)
        for k, lab in enumerate(r["labels"]):
            if lab == "O":
                continue
            s = stats[lab]; s["n"] += 1
            if mask[k]:
                s["flag"] += 1
                cid = env.v.cell_of[ids[k]]
                pv = env.prior_vec(lab, cid)
                s["B"].append(min(1.0, float(np.exp(e_t[k]) * pv.max())))
    rows, P, M = [], [], []
    for lab, s in stats.items():
        cnt = env.prior_counts.get(lab, Counter())
        p0 = cnt.most_common(1)[0][1] / max(sum(cnt.values()), 1) if cnt else 0.0
        rr = s["flag"] / max(s["n"], 1)
        B = float(np.mean(s["B"])) if s["B"] else 0.0
        pred = 100 * (rr * (q * B + (1 - q) * p0) + (1 - rr) * (q + (1 - q) * p0))
        rows.append([lab, s["n"], f"{100 * rr:.1f}", f"{B:.3f}", f"{pred:.1f}", f"{meas[lab]['A-Inv']:.1f}"])
        P.append(pred); M.append(meas[lab]["A-Inv"])
    rows.sort(key=lambda x: -float(x[-1]))
    r_, p_ = pearsonr(P, M)
    mae = float(np.mean(np.abs(np.array(P) - np.array(M))))
    rows.append(["Pearson r (predicted vs measured)", "", "", "", f"{r_:.3f}", f"MAE {mae:.1f}"])
    save_table("supp_cell_prediction", ["Identifier type", "gold tokens", "recall (%)", "mean cell bound B",
                                        "predicted A-Inv (%)", "measured A-Inv (%)"], rows, TAB,
               "Per-type A-Inv TRF1 predicted from recall and cell composition alone (no attack simulation), "
               "against the simulated measurement (Our pipeline, native TEE model, seed 42).")
    print(f"pearson r={r_:.3f} p={p_:.2g} MAE={mae:.1f}")


class OracleEnv(Env):
    """The same environment with a perfect detector: every gold sensitive token is flagged, nothing else."""

    def detect(self, rec):
        k = rec["id"]
        if k not in self._det_cache:
            mask = np.array([l != "O" for l in rec["labels"]])
            self._det_cache[k] = (mask, mask.astype(float))
        return self._det_cache[k]


def run_oracle():
    env, recs, en, mon = setup()
    from promptleak.data.corpus import generate
    attacker = generate(4000, seed=31337)
    oenv = OracleEnv(env.v, env.det, DEFAULT, SIM, attacker)
    full = promptleak(SP, rho=SIM.rho_overrun)
    spec = [(SP, full, DEFAULT.epsilon),
            ("PrivacyAsst-style", Defence("PrivacyAsst-style", input_mech="privacyasst"), DEFAULT.epsilon),
            ("Redaction + TEE and slot", replace(full, name="Redaction + TEE and slot", input_mech="redact"), DEFAULT.epsilon)]
    rows = []
    for tag, e in [("Trained detector (default)", env), ("Perfect detector (gold labels)", oenv)]:
        r = RV.run(e, recs, spec, en, mon)
        for key, _, _ in spec:
            rows.append([tag] + RV.row(key, r[key]))
        print(tag, {k: round(float(np.mean(r[k]["Mean"])), 1) for k, _, _ in spec}, flush=True)
    bt = RV.by_type(oenv, recs, full, en, mon)
    save_table("supp_oracle_detector", ["Detector", "Defence"] + ATTACKS + ["Mean"], rows, TAB,
               f"TRF1 (%) with the trained detector and with a perfect detector that flags exactly the gold sensitive "
               f"tokens; mean ± 95% CI (t) over {len(SEEDS)} seeds, {RV.N_EVAL} prompts per seed. With a perfect detector "
               "the remaining output-side leakage of substitution is cell disclosure alone.")
    save_table("supp_oracle_detector_by_type", ["Identifier type", "A-Sfx", "A-Inv", "A-Adapt"],
               [[lab, f"{v['A-Sfx']:.1f}", f"{v['A-Inv']:.1f}", f"{v['A-Adapt']:.1f}"]
                for lab, v in sorted(bt.items(), key=lambda x: -x[1]["A-Inv"])], TAB,
               "Our pipeline (native TEE model) with a perfect detector, TRF1 (%) by identifier type (seed 42).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lhs", "prior", "learned", "cellpred", "oracle"])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    {"lhs": lambda: run_lhs(a.draws, a.n, a.workers), "prior": run_prior, "learned": run_learned,
     "cellpred": run_cellpred, "oracle": run_oracle}[a.what]()
