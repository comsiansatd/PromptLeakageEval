# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Rebuild every table and figure of the Our pipeline paper from fresh runs.

    python experiments/run_all.py                 # default size (~30-40 min on 2 CPU cores)
    python experiments/run_all.py --quick         # smoke test (~5 min)
    python experiments/run_all.py --n-eval 8400   # full English test set per seed

Outputs: outputs/tables/*.{csv,md,tex}, outputs/figures/*.{png,pdf}, outputs/logs/*.json
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    # fix the OpenBLAS CPU kernel so that k-means cells, and hence every digit, match across x86 CPUs
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from promptleak.config import DEFAULT, SIM, SEEDS                       # noqa: E402
from promptleak.data.corpus import generate, utility_tasks              # noqa: E402
from promptleak.detector import Detector, recall_precision              # noqa: E402
from promptleak.privacy import schedule, substitute, fragment           # noqa: E402
from promptleak.report import C, INK, INK2, ci95, fmt, save_table, savefig, plt  # noqa: E402
from promptleak.runtime import evaluate_monitor                         # noqa: E402
from promptleak.secure import selftest                                  # noqa: E402
from promptleak.simulation import (ATTACKS, Defence, Env, ablations, promptleak,  # noqa: E402
                                   standard_defences, utility)
from promptleak.vocab import Vocab                                      # noqa: E402

ENV = None
RECS = None
TASKS = None
OUT = os.path.join(ROOT, "outputs")
TAB, FIG, LOG = (os.path.join(OUT, d) for d in ("tables", "figures", "logs"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- setup
def build(quick):
    cache = os.path.join(ROOT, "data", "env.pkl")
    recs = generate(12000, seed=2026)
    attacker = generate(4000, seed=31337)
    det_train = [r for r in generate(6000, seed=99) if r["lang"] == "en" and r["template"].endswith("-0")]
    tasks = utility_tasks(300 if quick else 600)
    if os.path.exists(cache):
        vocab, det = pickle.load(open(cache, "rb"))
        log("loaded vocab/detector cache")
    else:
        toks = [t for r in recs + attacker + det_train for t in r["tokens"]]
        toks += [t for u in utility_tasks(600) for t in u["tokens"]] + [str(i) for i in range(200)]
        vocab = Vocab(toks, d=DEFAULT.embed_dim, cell_size=DEFAULT.cell_size)
        det = Detector(DEFAULT.alpha, DEFAULT.beta, DEFAULT.tau_sigma).fit(det_train)
        pickle.dump((vocab, det), open(cache, "wb"))
        log(f"vocab {len(vocab.itos)} tokens, {len(vocab.cells)} cells; detector trained on {len(det_train)} prompts")
    with open(os.path.join(ROOT, "data", "promptbench_leak.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return Env(vocab, det, DEFAULT, SIM, attacker), recs, tasks


# --------------------------------------------------------------------------- workers
def _job(args):
    dname, defence, rec_ids, seed, eps, adapt_T, mon, attacks, link = args
    rng = np.random.default_rng(seed)
    per = []
    for i in rec_ids:
        res = ENV.attack_record(RECS[i], defence, rng, eps, attacks=attacks, adapt_T=adapt_T,
                                monitor_det=mon, link_mentions=link)
        per.append({a: res[a] for a in attacks})
    return dname, seed, eps, adapt_T, per


def run_jobs(pool, jobs):
    out = defaultdict(list)
    for dname, seed, eps, T, per in pool.imap_unordered(_job, jobs):
        out[(dname, seed, eps, T)] = per
    return out


def trf1_from(per, attack):
    tp = sum(p[attack][0] for p in per); n = sum(p[attack][2] for p in per)
    return 100.0 * tp / max(n, 1)


def bootstrap_trf1(R, a_name, b_name, attack, seeds, key, rng, n_boot=1000):
    """Paired bootstrap of TRF1(a) - TRF1(b) on the same prompts.

    The point estimate is exactly the difference of the Fig. 3 means (per-seed TRF1 averaged
    over seeds). Each resample draws prompts with replacement within every seed, recomputes
    both TRF1 values on the resampled prompts, and averages the per-seed differences.
    Returns (difference in points, one-sided p for "b is not better than a").
    """
    per_seed = []
    for s in seeds:
        A = np.array([[p[attack][0], p[attack][2]] for p in R[(a_name, s) + key]], dtype=float)
        Bm = np.array([[p[attack][0], p[attack][2]] for p in R[(b_name, s) + key]], dtype=float)
        per_seed.append((A, Bm))
    point = float(np.mean([trf1_from(R[(a_name, s) + key], attack) - trf1_from(R[(b_name, s) + key], attack)
                           for s in seeds]))
    bs = np.empty(n_boot)
    for k in range(n_boot):
        diffs = []
        for A, Bm in per_seed:
            i = rng.integers(0, len(A), len(A))
            diffs.append(100.0 * (A[i, 0].sum() / max(A[i, 1].sum(), 1) - Bm[i, 0].sum() / max(Bm[i, 1].sum(), 1)))
        bs[k] = np.mean(diffs)
    return point, float((bs <= 0).mean())


def bootstrap_ci(R, a_name, b_name, attack, seeds, key, rng, n_boot=10000):
    """As bootstrap_trf1, but returns (difference, 95% percentile CI low, high, two-sided p).

    p is the bootstrap proportion of resampled differences on the far side of zero, doubled;
    with 10,000 resamples it cannot be resolved below 0.0001 and is then reported as <0.001.
    """
    per_seed = []
    for s in seeds:
        A = np.array([[p[attack][0], p[attack][2]] for p in R[(a_name, s) + key]], dtype=float)
        Bm = np.array([[p[attack][0], p[attack][2]] for p in R[(b_name, s) + key]], dtype=float)
        per_seed.append((A, Bm))
    point = float(np.mean([trf1_from(R[(a_name, s) + key], attack) - trf1_from(R[(b_name, s) + key], attack)
                           for s in seeds]))
    bs = np.empty(n_boot)
    for k in range(n_boot):
        diffs = []
        for A, Bm in per_seed:
            i = rng.integers(0, len(A), len(A))
            diffs.append(100.0 * (A[i, 0].sum() / max(A[i, 1].sum(), 1) - Bm[i, 0].sum() / max(Bm[i, 1].sum(), 1)))
        bs[k] = np.mean(diffs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min(float((bs <= 0).mean()), float((bs >= 0).mean())))
    return point, float(lo), float(hi), p


def holm(ps):
    """Holm step-down adjustment of a list of p-values."""
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


# --------------------------------------------------------------------------- main
def main():
    global ENV, RECS, TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-eval", type=int, default=None, help="English test prompts per seed")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--reuse-latency", action="store_true",
                    help="re-use outputs/logs/latency_raw.json from the reference run instead of re-measuring")
    a = ap.parse_args()
    n_eval = a.n_eval or (200 if a.quick else 600)
    seeds = SEEDS[:2] if a.quick else SEEDS
    for d in (TAB, FIG, LOG):
        os.makedirs(d, exist_ok=True)
    t_start = time.time()

    log("crypto self-test:", selftest())
    ENV, RECS, TASKS = build(a.quick)
    hp = DEFAULT
    test_idx = {lang: [i for i, r in enumerate(RECS) if r["split"] == "test" and r["lang"] == lang]
                for lang in ["en", "es", "de", "zh", "ar"]}
    en = test_idx["en"]
    log(f"test prompts: " + ", ".join(f"{k}={len(v)}" for k, v in test_idx.items()))

    # ---------------- KL monitor ----------------
    mon = evaluate_monitor(seed=0, hp=hp)
    MON = mon["detection"]
    log(f"KL monitor: detection {MON:.3f}, FP {mon['false_positive']:.3f}, drift detection {mon['detection_drift']:.3f}")

    # ---------------- detector recall per language ----------------
    det_stats = {lang: recall_precision(ENV.det, [RECS[i] for i in idx[:400]]) for lang, idx in test_idx.items()}

    pool = mp.get_context("fork").Pool(a.workers)

    def sample(idx, seed, n):
        r = np.random.default_rng(seed)
        return list(r.choice(idx, size=min(n, len(idx)), replace=False))

    # ================= Fig. 3 (leakage per attack and defence) =================
    log("Fig. 3 data: reconstruction per attack and defence")
    defs = standard_defences(rho_native=SIM.rho_overrun)
    jobs = [(d.name, d, sample(en, s, n_eval), s, hp.epsilon, SIM.adapt_T, MON, ATTACKS, True)
            for d in defs for s in seeds]
    R5 = run_jobs(pool, jobs)
    rows, t5 = [], {}
    for d in defs:
        cells = []
        allm = []
        for att in ATTACKS:
            vals = [trf1_from(R5[(d.name, s, hp.epsilon, SIM.adapt_T)], att) for s in seeds]
            m, h = ci95(vals); cells.append(fmt(m, h)); t5[(d.name, att)] = vals
        means = [np.mean([t5[(d.name, att)][k] for att in ATTACKS]) for k in range(len(seeds))]
        m, h = ci95(means); t5[(d.name, "Mean")] = means
        rows.append([d.name] + cells + [fmt(m, h)])
    save_table("fig3_data_trf1", ["Defence"] + ATTACKS + ["Mean"], rows, TAB,
               f"TRF1 (%) per attack, mean ± 95% CI over {len(seeds)} seeds, {n_eval} English prompts per seed, eps={hp.epsilon}. "
               f"A-Adapt uses T={SIM.adapt_T} queries. Simulated channels; not hardware measurements.")

    # paired bootstrap: Our pipeline (native) vs strongest baseline
    base_names = ["Output-noise", "InferDPT-style", "PrivacyAsst-style", "Penetralium-style"]
    strongest = min(base_names, key=lambda b: np.mean(t5[(b, "Mean")]))
    sp = "Our pipeline (native TEE model)"
    brng = np.random.default_rng(0)
    boot_rows = []
    for att in ATTACKS:
        d, p = bootstrap_trf1(R5, strongest, sp, att, seeds, (hp.epsilon, SIM.adapt_T), brng)
        boot_rows.append([att, f"{d:.1f}", "<0.001" if p < 0.001 else f"{p:.3f}"])
    save_table("fig3_data_bootstrap", ["Attack", f"{strongest} minus Our pipeline (pp)", "p (paired bootstrap, 1000)"],
               boot_rows, TAB, f"Paired bootstrap of TRF1, Our pipeline (native model) vs strongest baseline ({strongest}).")
    # effect sizes with 95% CIs and Holm-adjusted two-sided p over the six attacks, against two comparators
    ci_rows = []
    for comp in [strongest, "PrivacyAsst-style"]:
        crng = np.random.default_rng(1)
        res = [bootstrap_ci(R5, sp, comp, att, seeds, (hp.epsilon, SIM.adapt_T), crng) for att in ATTACKS]
        adj = holm([r[3] for r in res])
        for att, (dd, lo, hi, p), pa in zip(ATTACKS, res, adj):
            fp = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
            ci_rows.append([comp, att, f"{dd:+.1f}", f"[{lo:+.1f}, {hi:+.1f}]", fp(p), fp(pa)])
    save_table("fig3_data_effects", ["Comparator", "Attack", "Our pipeline minus comparator (pp)", "95% bootstrap CI",
                                     "p (two-sided)", "p (Holm, six attacks)"], ci_rows, TAB,
               "Paired bootstrap (10,000 resamples of prompts within each seed) of the TRF1 difference between "
               "Our pipeline (native TEE model) and a comparator; negative = Our pipeline leaks less.")

    # per-type diagnostic for Our pipeline (which identifier types leak, and through which attack)
    type_rows = per_type_breakdown(sp, defs, seeds, n_eval, en, MON, pool)
    save_table("table4_trf1_by_type", ["Identifier type", "n tokens"] + ATTACKS, type_rows, TAB,
               "Diagnostic: Our pipeline (native model) TRF1 by gold identifier type, seed 42.")
    type_rows5 = per_type_breakdown_seeds(sp, defs, seeds, n_eval, en, MON)
    save_table("table4_trf1_by_type_5seeds", ["Identifier type", "n tokens (all seeds)"] + ATTACKS, type_rows5, TAB,
               f"Our pipeline (native model) TRF1 by gold identifier type, mean ± 95% CI (t) over {len(seeds)} seeds.")

    # ================= flagged tokens per prompt (supplementary) =================
    log("supp_nsens: flagged tokens per prompt")
    groups = {
        "PromptBench-Leak (all, en)": [RECS[i] for i in en],
        "PromptBench-Leak (PII prompts, en)": [RECS[i] for i in en if RECS[i]["domain"] != "clinical-dense"
                                              and any(l != "O" for l in RECS[i]["labels"])],
        "Clinical-dense subset (i2b2 stand-in)": [RECS[i] for i in en if RECS[i]["domain"] == "clinical-dense"],
    }
    t3 = []
    for g, rs in groups.items():
        ns = np.array([int(ENV.detect(r)[0].sum()) for r in rs])
        ns_pos = np.maximum(ns, 1)
        t3.append([g, len(rs), int(np.median(ns)), int(np.percentile(ns, 95)),
                   f"{hp.epsilon / np.median(ns_pos):.3f}", f"{hp.epsilon / np.percentile(ns_pos, 95):.3f}"])
    save_table("supp_nsens", ["Corpus", "prompts", "n_sens median", "n_sens 95th pct", "mean eps_t median",
                                "mean eps_t 95th pct"], t3, TAB,
               f"Detector-flagged tokens per prompt and mean per-token budget eps/n_sens at eps={hp.epsilon}.")

    # ================= utility (supplementary) =================
    log("supp_utility: proxy tasks")
    U = {}
    for d in [Defence("Unprotected"), promptleak("Our pipeline")]:
        for s in seeds:
            U[(d.name, s)] = utility(ENV, TASKS, d, np.random.default_rng(s), hp.epsilon)
    names = {"lookup": "Lookup QA acc. (MMLU proxy)", "arith": "Arithmetic EM (GSM8K proxy)",
             "summary": "Token-overlap ROUGE-L (XSum proxy)"}
    rows6 = []
    ret = []
    for k, lab in names.items():
        u0 = [100 * U[("Unprotected", s)][k] for s in seeds]
        u1 = [100 * U[("Our pipeline", s)][k] for s in seeds]
        rows6.append([lab, fmt(*ci95(u0)), fmt(*ci95(u1))])
    for s in seeds:
        ret.append(100 * np.mean([U[("Our pipeline", s)][k] / max(U[("Unprotected", s)][k], 1e-9) for k in names]))
    rows6.append(["Mean retention (%)", "100", fmt(*ci95(ret))])
    save_table("supp_utility", ["Task", "Unprotected", "Our pipeline"], rows6, TAB,
               "Utility on synthetic non-PII proxy tasks (mean ± 95% CI over seeds). Proxies, not MMLU/GSM8K/XSum; "
               "run experiments/hf_utility.py on a device for the real benchmarks.")

    # ================= multilingual (supplementary) =================
    log("supp_multilingual")
    sp_def = promptleak("Our pipeline", rho=SIM.rho_overrun)
    jobs = [(lang, sp_def, sample(idx, s, n_eval // 2), s, hp.epsilon, SIM.adapt_T, MON, ATTACKS, True)
            for lang, idx in test_idx.items() for s in seeds]
    R9 = run_jobs(pool, jobs)
    rows9, base = [], None
    for lang in ["en", "es", "de", "zh", "ar"]:
        means = [np.mean([trf1_from(R9[(lang, s, hp.epsilon, SIM.adapt_T)], att) for att in ATTACKS]) for s in seeds]
        m, h = ci95(means)
        base = m if lang == "en" else base
        rows9.append([{"en": "English", "es": "Spanish", "de": "German", "zh": "Chinese", "ar": "Arabic"}[lang],
                      f"{100 * det_stats[lang][0]:.1f}", f"{100 * det_stats[lang][1]:.1f}", fmt(m, h),
                      "-" if lang == "en" else f"{m - base:+.1f}"])
    save_table("supp_multilingual", ["Language", "NER recall (%)", "NER precision (%)", "Mean TRF1 (%)", "Δ vs English"],
               rows9, TAB, "Detector recall and six-attack mean TRF1 by language (Our pipeline, native model). "
                           "Detector trained on English only.")

    # ================= Table 7 / Fig. 8 latency =================
    lat_rows = None
    if a.reuse_latency:
        lat_rows = json.load(open(os.path.join(LOG, "latency_raw.json")))
        latency_outputs(lat_rows, float(np.mean([r["slot_ms"] for r in lat_rows])))
    elif not a.skip_latency:
        log("Table 7 / Fig. 8: latency on this host")
        from promptleak.latency import measure
        lengths = (32, 64, 128, 256, 512, 1024, 2048) if not a.quick else (64, 128, 512, 1024)
        lat_rows, slot = measure(ENV, [RECS[i] for i in en], lengths=lengths, runs=3 if a.quick else 5,
                                 log=lambda *x: log(*x))
        json.dump(lat_rows, open(os.path.join(LOG, "latency_raw.json"), "w"), indent=1)
        latency_outputs(lat_rows, slot)

    # ================= Table 5 ablation =================
    log("Table 5: ablation")
    abl = ablations(rho=SIM.rho_overrun)
    jobs = [(d.name, d, sample(en, s, n_eval), s, hp.epsilon, SIM.adapt_T, MON, ATTACKS, True)
            for d in abl for s in seeds]
    R8 = run_jobs(pool, jobs)
    jobs_nolink = [(d.name, d, sample(en, s, n_eval), s, hp.epsilon, SIM.adapt_T, MON, ATTACKS, False)
                   for d in abl[:3] for s in seeds]
    R8n = run_jobs(pool, jobs_nolink)
    full = np.mean([np.mean([trf1_from(R8[("Full pipeline", s, hp.epsilon, SIM.adapt_T)], att) for att in ATTACKS]) for s in seeds])
    per_att_full = {att: np.mean([trf1_from(R8[("Full pipeline", s, hp.epsilon, SIM.adapt_T)], att) for s in seeds]) for att in ATTACKS}
    lat128 = None
    if lat_rows:
        L = [r for r in lat_rows if r["n"] == 128] or [r for r in lat_rows if r["n"] == min(x["n"] for x in lat_rows)]
        lat128 = {k: np.mean([r[k] for r in L]) for k in ("unprotected", "ner", "frag", "dp", "enc", "pad", "monitor", "evict")}
    rows8, profiles = [], {}
    for d in abl:
        per_att = {att: np.mean([trf1_from(R8[(d.name, s, hp.epsilon, SIM.adapt_T)], att) for s in seeds]) for att in ATTACKS}
        m = np.mean(list(per_att.values()))
        rise = {att: per_att[att] - per_att_full[att] for att in ATTACKS}
        top = max(rise, key=rise.get)
        profiles[d.name] = np.array([rise[att] for att in ATTACKS])
        uret = []
        for s in seeds[:3]:
            u = utility(ENV, TASKS, d, np.random.default_rng(s), hp.epsilon)
            u0 = U[("Unprotected", s)] if ("Unprotected", s) in U else {k: 1.0 for k in u}
            uret.append(100 * np.mean([u[k] / max(u0[k], 1e-9) for k in u]))
        lat = "-"
        if lat128:
            comp = {"- Constant-time slot": "pad", "- Fragmentation": "frag", "- Embedding encryption": "enc",
                    "- DP substitution": "dp"}
            tot = lat128["unprotected"] + sum(lat128[k] for k in ("ner", "frag", "dp", "enc", "pad", "monitor"))
            if d.name == "Unprotected":
                lat = f"{lat128['unprotected']:.0f}"
            else:
                lat = f"{tot - lat128.get(comp.get(d.name, ''), 0.0):.0f}"
        rows8.append([d.name, f"{m:.1f}", "-" if d.name == "Full pipeline" else f"{m - full:+.1f}",
                      "-" if d.name in ("Full pipeline", "Unprotected") else f"{top} ({rise[top]:+.1f})",
                      fmt(*ci95(uret)), lat])
    save_table("table5_ablation", ["Configuration", "TRF1 (%)", "Δ", "Largest rise", "Utility retention (%)",
                                   "Latency n=128 (ms, host)"], rows8, TAB,
               "Leave-one-out ablation (six-attack mean TRF1; utility on proxy tasks; latency on this host).")
    rows8n = []
    for d in abl[:3]:
        m = np.mean([np.mean([trf1_from(R8n[(d.name, s, hp.epsilon, SIM.adapt_T)], att) for att in ATTACKS]) for s in seeds])
        rows8n.append([d.name, f"{m:.1f}"])
    save_table("table5_ablation_unlinked", ["Configuration", "TRF1 (%), attacker cannot link mentions"], rows8n, TAB,
               "Sensitivity check: the same ablation when the attacker cannot tell which mentions refer to one entity.")

    # separability (Sec. 3.2.6)
    stages = ["- Constant-time slot", "- Fragmentation", "- Embedding encryption", "- DP substitution"]
    cos_rows = []
    for s1 in stages:
        r = [s1]
        for s2 in stages:
            u, v = profiles[s1], profiles[s2]
            den = np.linalg.norm(u) * np.linalg.norm(v)
            r.append(f"{(u @ v) / den:.2f}" if den > 0 else "n/a")
        cos_rows.append(r)
    save_table("supp_ablation_separability", ["Removed stage"] + [s.replace("- ", "") for s in stages], cos_rows, TAB,
               "Cosine similarity of per-attack TRF1-increase profiles when each stage is removed (Sec. 3.2.6).")

    # ================= Fig 5 adaptive =================
    log("Fig 5: adaptive querying")
    Ts = [1, 4, 16, 64, 256, 1024, 5000]
    n_ad = max(60, n_eval // 4)
    cfgs = [promptleak("Our pipeline (native TEE model)", rho=SIM.rho_overrun), Defence("Output-noise", output_noise="dp_logit"),
            replace(promptleak("Our pipeline (emulated, no isolation)", rho=SIM.rho_overrun), tee="emulated")]
    jobs = [(d.name, d, sample(en, s, n_ad), s, hp.epsilon, T, MON, ["A-Adapt"], True) for d in cfgs[:2] for T in Ts for s in seeds]
    R5a = run_jobs(pool, jobs)
    pickle.dump({"table5": dict(R5), "fig5": dict(R5a)}, open(os.path.join(LOG, "raw_results.pkl"), "wb"))
    fig5(R5a, Ts, seeds, hp, t5, cfgs)

    # ================= Figs. 5-6 epsilon sweep =================
    log("Figs. 5-6: epsilon sweep")
    eps_grid = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
    sweep_defs = [promptleak("Our pipeline", rho=SIM.rho_overrun), Defence("Output-noise", output_noise="dp_logit"),
                  Defence("InferDPT-style", input_mech="inferdpt")]
    sw_seeds = seeds[:3]
    n_sw = max(80, n_eval // 3)
    jobs = [(d.name, d, sample(en, s, n_sw), s, e, SIM.adapt_T, MON, ATTACKS, True)
            for d in sweep_defs for e in eps_grid for s in sw_seeds]
    RS = run_jobs(pool, jobs)
    US = {(d.name, e, s): utility(ENV, TASKS, d, np.random.default_rng(s), e)
          for d in sweep_defs for e in eps_grid for s in sw_seeds}
    pickle.dump({"table5": dict(R5), "fig5": dict(R5a), "sweep": dict(RS), "sweep_utility": US},
                open(os.path.join(LOG, "raw_results.pkl"), "wb"))
    fig6_7(RS, US, sweep_defs, eps_grid, sw_seeds, hp, lat_rows, en, pool, MON, n_sw)

    fig1()
    # ---------------- Tables 1-3 (design tables) ----------------
    design_tables(hp, mon)
    json.dump({"monitor": {k: v for k, v in mon.items() if k != "p_ref"}, "detector": det_stats,
               "n_eval_per_seed": n_eval, "seeds": seeds, "runtime_min": (time.time() - t_start) / 60,
               "sim_params": SIM.__dict__, "hyper": hp.as_dict()},
              open(os.path.join(LOG, "run_summary.json"), "w"), indent=1, default=str)
    pool.close()
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


# --------------------------------------------------------------------------- helpers
def per_type_breakdown_seeds(sp, defs, seeds, n_eval, en, MON):
    """Per-type TRF1 for every seed (same prompt samples as Fig. 3); mean ± 95% CI over seeds."""
    d = [x for x in defs if x.name == sp][0]
    per = defaultdict(lambda: defaultdict(list)); ntok = defaultdict(int)
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = list(np.random.default_rng(s).choice(en, size=min(n_eval, len(en)), replace=False))
        agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for i in idx:
            r = RECS[i]
            for lab in sorted({l for l in r["labels"] if l != "O"}):
                sub = dict(r)
                sub["labels"] = [l if l == lab else "O" for l in r["labels"]]
                res = ENV.attack_record(sub, d, rng, DEFAULT.epsilon, monitor_det=MON)
                for att in ATTACKS:
                    agg[lab][att][0] += res[att][0]; agg[lab][att][1] += res[att][2]
        for lab, v in agg.items():
            ntok[lab] += v["A-Inv"][1]
            for att in ATTACKS:
                per[lab][att].append(100 * v[att][0] / max(v[att][1], 1))
    rows = []
    for lab in sorted(per, key=lambda l: -np.mean(per[l]["A-Inv"])):
        rows.append([lab, ntok[lab]] + [fmt(*ci95(per[lab][a])) for a in ATTACKS])
    return rows


def per_type_breakdown(sp, defs, seeds, n_eval, en, MON, pool):
    d = [x for x in defs if x.name == sp][0]
    rng = np.random.default_rng(seeds[0])
    idx = list(np.random.default_rng(seeds[0]).choice(en, size=min(n_eval, len(en)), replace=False))
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i in idx:
        r = RECS[i]
        for lab in sorted({l for l in r["labels"] if l != "O"}):
            sub = dict(r)
            sub["labels"] = [l if l == lab else "O" for l in r["labels"]]
            res = ENV.attack_record(sub, d, rng, DEFAULT.epsilon, monitor_det=MON)
            for att in ATTACKS:
                agg[lab][att][0] += res[att][0]; agg[lab][att][1] += res[att][2]
    rows = []
    for lab in sorted(agg, key=lambda l: -agg[l]["A-Inv"][1]):
        rows.append([lab, agg[lab]["A-Inv"][1]] + [f"{100 * agg[lab][a][0] / max(agg[lab][a][1], 1):.1f}" for a in ATTACKS])
    return rows


def latency_outputs(rows, slot):
    ns = sorted({r["n"] for r in rows})
    comps = [("ner", "NER + regex"), ("frag", "Fragmentation"), ("dp", "DP substitution"),
             ("enc", "Embedding encryption (+ TEE decrypt)"), ("pad", "Constant-time padding (64 tok)"),
             ("monitor", "KL monitor"), ("evict", "KV eviction")]
    n0 = 128 if 128 in ns else ns[0]
    R = [r for r in rows if r["n"] == n0]
    base = ci95([r["unprotected"] for r in R])
    t7 = [["Unprotected end-to-end", fmt(*base), "100", fmt(*base), "100"]]
    tot_hw, tot_sw = np.zeros(len(R)), np.zeros(len(R))
    for k, lab in comps:
        hw = np.array([r[k] for r in R])
        sw = np.array([r["enc_sw"] if k == "enc" else (r["evict_sw"] if k == "evict" else r[k]) for r in R])
        tot_hw += hw; tot_sw += sw
        t7.append([lab, fmt(*ci95(hw), nd=2), f"{100 * hw.mean() / base[0]:.1f}", fmt(*ci95(sw), nd=2),
                   f"{100 * sw.mean() / base[0]:.1f}"])
    t7.append(["Total overhead", fmt(*ci95(tot_hw), nd=1), f"{100 * tot_hw.mean() / base[0]:.1f}",
               fmt(*ci95(tot_sw), nd=1), f"{100 * tot_sw.mean() / base[0]:.1f}"])
    save_table("table7_latency", ["Component", "ms (AES-NI)", "% of baseline", "ms (software AES)", "% of baseline"],
               t7, TAB, f"Latency breakdown on this host, ProxyLM, {n0} input and 64 output tokens, "
                        f"{len(R)} runs; slot = {slot:.2f} ms (p99). Not device measurements.")
    enc_rows = [[n, f"{np.mean([r['enc_hw_d4096'] for r in rows if r['n'] == n]):.2f}",
                 f"{np.mean([r['enc_sw_d4096'] for r in rows if r['n'] == n]):.2f}"] for n in ns]
    save_table("table7b_encryption_d4096", ["prompt tokens", "AES-GCM ms, d=4096 (AES-NI)", "AES-GCM ms, d=4096 (software AES)"],
               enc_rows, TAB, "Stage-3 encryption cost at LLaMA-3-8B embedding width on this host.")

    # Fig 3: stacked components at n0, two AES conditions
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    labels = ["Host, AES-NI", "Host, software AES"]
    for row, key in enumerate(["hw", "sw"]):
        left = 0.0
        for j, (k, lab) in enumerate(comps):
            vals = [r["enc_sw"] if (key == "sw" and k == "enc") else (r["evict_sw"] if (key == "sw" and k == "evict") else r[k]) for r in R]
            w = 100 * np.mean(vals) / base[0]
            ax.barh(row, w, left=left, color=C[j % len(C)], edgecolor="white", linewidth=1.5, height=0.55,
                    label=lab if row == 0 else None)
            left += w
        ax.text(left + 0.3, row, f"{left:.1f}%", va="center", fontsize=8, color=INK)
    ax.axvline(15, color=INK2, ls="--", lw=1)
    ax.text(15.4, -0.42, "15% budget", fontsize=8, color=INK2, ha="left", va="center")
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel(f"Overhead (% of unprotected latency), n = {n0}")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    savefig(fig, "suppfig_overhead_by_component", FIG)

    # Fig 4: overhead vs prompt length
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for j, (key, lab) in enumerate([("hw", "Host, AES-NI"), ("sw", "Host, software AES")]):
        ys, lo, hi = [], [], []
        for n in ns:
            Rn = [r for r in rows if r["n"] == n]
            ov = []
            for r in Rn:
                s = sum(r[k] for k, _ in comps if k not in ("enc", "evict"))
                s += r["enc_sw"] if key == "sw" else r["enc"]
                s += r["evict_sw"] if key == "sw" else r["evict"]
                ov.append(100 * s / r["unprotected"])
            m, h = ci95(ov); ys.append(m); lo.append(m - h); hi.append(m + h)
        ax.plot(ns, ys, color=C[j], marker="o", ms=4)
        ax.fill_between(ns, lo, hi, color=C[j], alpha=0.15, lw=0)
        ax.annotate(lab, (ns[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.axhline(15, color=INK2, ls="--", lw=1); ax.text(ns[0], 15.6, "15% budget", fontsize=8, color=INK2)
    ax.axvline(512, color=INK2, ls=":", lw=1); ax.text(540, ax.get_ylim()[1] * 0.92, "KV eviction\nbegins", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_xlabel("Prompt length (tokens)"); ax.set_ylabel("Latency overhead (%)")
    savefig(fig, "fig8_overhead_vs_length", FIG)


def fig5(R, Ts, seeds, hp, t5, cfgs):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.32})
    ax = axes[0]
    fit_rows = []
    for j, d in enumerate(cfgs[:2]):
        Ms, Hs = [], []
        for T in Ts:
            m, h = ci95([trf1_from(R[(d.name, s, hp.epsilon, T)], "A-Adapt") for s in seeds]); Ms.append(m); Hs.append(h)
        Ms, Hs = np.array(Ms), np.array(Hs)
        ax.plot(Ts, Ms, "o", color=C[j], ms=5, label=d.name.replace(" (native TEE model)", ""))
        ax.fill_between(Ts, Ms - Hs, Ms + Hs, color=C[j], alpha=0.15, lw=0)
        f = lambda T, a_, c_, b_: a_ + c_ * np.power(T, b_)
        try:
            p, cov = curve_fit(f, np.array(Ts, float), Ms, p0=[max(Ms[0] - 1, 0), 1.0, 0.3],
                               bounds=([-100, 0, 0], [100, 100, 1.5]), maxfev=20000)
            se = np.sqrt(np.diag(cov)); pred = f(np.array(Ts, float), *p)
            r2 = 1 - ((Ms - pred) ** 2).sum() / max(((Ms - Ms.mean()) ** 2).sum(), 1e-12)
            tt = np.logspace(0, np.log10(Ts[-1]), 100)
            ax.plot(tt, f(tt, *p), "--", color=C[j], lw=1.3)
            fit_rows.append([d.name, f"{p[0]:.2f} ± {se[0]:.2f}", f"{p[1]:.2f} ± {se[1]:.2f}", f"{p[2]:.3f} ± {se[2]:.3f}", f"{r2:.3f}",
                             f"{Ms[0]:.1f}", f"{Ms[-1]:.1f}"])
        except Exception as e:  # fit can fail if the curve is flat/saturated
            fit_rows.append([d.name, "fit failed", str(e)[:30], "", "", f"{Ms[0]:.1f}", f"{Ms[-1]:.1f}"])
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.99, 0.02, "dashed: fit a + c·T^b; band: 95% CI", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("Query budget T"); ax.set_ylabel("A-Adapt TRF1 (%)")
    ax.set_title("(a) Adaptive querying", loc="left", fontsize=9, color=INK)
    save_table("fig7_data_fit", ["Defence", "a", "c", "b", "R²", "TRF1 at T=1", f"TRF1 at T={Ts[-1]}"], fit_rows, TAB,
               "Fit TRF1(T) = a + c·T^b over the query budgets (±1 s.e.); descriptive within the measured range only.")
    # (b) six-attack mean at T=1 and T=Tmax: other five attacks from Fig. 3
    ax = axes[1]
    names = [cfgs[0].name, "Output-noise"]
    for k, (T, col) in enumerate([(1, C[0]), (Ts[-1], C[1])]):
        vals = []
        for nm in names:
            others = [np.mean(t5[(nm, att)]) for att in ATTACKS if att != "A-Adapt"]
            ad = np.mean([trf1_from(R[(nm, s, hp.epsilon, T)], "A-Adapt") for s in seeds])
            vals.append(np.mean(others + [ad]))
        x = np.arange(len(names)) + (k - 0.5) * 0.36
        ax.bar(x, vals, width=0.34, color=col, edgecolor="white", linewidth=1.5, label=f"T = {T}")
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["Our pipeline", "Output-noise"])
    ax.set_ylabel("Six-attack mean TRF1 (%)"); ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, max(70, ax.get_ylim()[1] * 1.08))
    ax.set_title("(b) Mean leakage", loc="left", fontsize=9, color=INK); ax.grid(axis="x", visible=False)
    savefig(fig, "fig7_adaptive", FIG)


def eps_axis(ax, eps_grid):
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(eps_grid))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{e:g}" for e in eps_grid]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("ε")



def draw_fig6(curves, eps_grid):
    """Fig. 6: privacy-utility plane. curves: [(name, X, Y)] in palette order, one point per budget."""
    from matplotlib.lines import Line2D
    markers = ["o", "s", "^", "D"]
    k15 = eps_grid.index(1.5)
    fig, ax = plt.subplots(figsize=(4.3, 3.1))
    for j, (name, X, Y) in enumerate(curves):
        ax.plot(X, Y, "-", color=C[j], lw=1.4, marker=markers[j], ms=4, zorder=3)
        ax.plot(X[k15], Y[k15], "o", ms=10, mfc="none", mec=INK, mew=1.1, zorder=4)
        if max(X) - min(X) < 1 and max(Y) - min(Y) < 2:      # all budgets coincide
            ax.annotate(f"{name}\n(all \u03b5 from {eps_grid[0]:g} to {eps_grid[-1]:g})", (X[-1], Y[-1]),
                        xytext=(9, -2), textcoords="offset points", fontsize=8, color=INK, va="center")
        else:
            ax.annotate(f"{name}\n\u03b5 = {eps_grid[-1]:g}", (X[-1], Y[-1]), xytext=(-2, 7),
                        textcoords="offset points", fontsize=8, color=INK, ha="right", va="bottom")
            ax.annotate(f"\u03b5 = {eps_grid[0]:g}", (X[0], Y[0]), xytext=(-2, -9),
                        textcoords="offset points", fontsize=8, color=INK2, ha="right", va="top")
    ax.annotate("better", xy=(31, 56), xytext=(40, 42), fontsize=8, color=INK2, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0))
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=INK, mew=1.1)],
              labels=["\u03b5 = 1.5 (default)"], loc="upper right", fontsize=8, handletextpad=0.3)
    ax.set_xlim(15, 62); ax.set_ylim(-9, 76)
    ax.set_xlabel("Leakage: six-attack mean TRF1 (%)")
    ax.set_ylabel("Utility: proxy-task mean (%)")
    savefig(fig, "fig6_privacy_utility", FIG)

def fig6_7(RS, US, defs, eps_grid, seeds, hp, lat_rows, en, pool, MON, n_sw):
    """Fig. 5: leakage against the budget. Proxy-task utility is tabulated (fig6_data_privacy_utility)
    but not plotted, because its mean averages two untouched tasks and one collapsed task."""
    def leak(name, e, atts=ATTACKS):
        return [np.mean([trf1_from(RS[(name, s, e, SIM.adapt_T)], att) for att in atts]) for s in seeds]

    def util(name, e):
        return [100 * np.mean(list(US[(name, e, s)].values())) for s in seeds]

    rows = []
    for d in defs:
        for e in eps_grid:
            rows.append([d.name, e, f"{np.mean(leak(d.name, e)):.1f}", f"{np.mean(util(d.name, e)):.1f}"])
    save_table("supp_privacy_utility", ["Defence", "epsilon", "TRF1 (%)", "Proxy utility (%)"], rows, TAB,
               "Six-attack mean TRF1 and proxy-task utility against the budget (proxy utility is not plotted).")
    per_rows = []
    for d in defs:
        for e in eps_grid:
            per_rows.append([d.name, e] + [fmt(*ci95(leak(d.name, e, [att]))) for att in ATTACKS])
    save_table("fig6_data_per_attack", ["Defence", "epsilon"] + ATTACKS, per_rows, TAB,
               f"TRF1 (%) per attack against the budget, mean ± 95% CI (t) over {len(seeds)} seeds.")

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax = axs[0]
    for j, d in enumerate(defs):
        L = np.array([leak(d.name, e) for e in eps_grid]); m = L.mean(1); h = np.array([ci95(r)[1] for r in L])
        ax.plot(eps_grid, m, "-o", color=C[j], ms=3.5, label=d.name)
        ax.fill_between(eps_grid, m - h, m + h, color=C[j], alpha=0.15, lw=0)
    ax.axvline(1.5, color=INK2, ls=":", lw=1); eps_axis(ax, eps_grid)
    ax.set_ylabel("Six-attack mean TRF1 (%)"); ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("(a) Mean leakage by method", loc="left", fontsize=9, color=INK)
    ax = axs[1]
    sp = defs[0].name
    for j, att in enumerate(ATTACKS):
        L = np.array([leak(sp, e, [att]) for e in eps_grid]); m = L.mean(1); h = np.array([ci95(r)[1] for r in L])
        ax.plot(eps_grid, m, "-o", color=C[j % len(C)], ms=3, label=att)
        ax.fill_between(eps_grid, m - h, m + h, color=C[j % len(C)], alpha=0.12, lw=0)
    ax.axvline(1.5, color=INK2, ls=":", lw=1); eps_axis(ax, eps_grid)
    ax.set_ylabel("TRF1 (%)"); ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.set_title("(b) Our pipeline, per attack", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    savefig(fig, "fig6_epsilon_sweep", FIG)


def fig1():
    """Mechanisms each design combines. For the pipeline, hatched cells are mechanisms it contains that gave no
    measurable benefit in the ablations of Section 5 (fragmentation, the weighted schedule, the output monitor)."""
    designs = ["HE-based inference", "InferDPT", "PrivacyAsst", "Penetralium", "TEE-only baseline",
               "Output-noise baseline", "Our pipeline"]
    mechs = ["Input DP", "Output noise", "Encryption", "TEE isolation", "KV-cache protection", "Constant-time decode",
             "Fragmentation", "Weighted DP schedule", "Output monitor"]
    M = np.array([
        [0, 0, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 1, 1, 1, 2, 2, 2],
    ])
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i in range(len(designs)):
        for j in range(len(mechs)):
            v = M[i, j]
            if v == 2:
                ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, facecolor="white", edgecolor=C[0],
                                           hatch="////", lw=1.0))
            else:
                ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, color=C[0] if v else "#f1f1f1", lw=0))
            if v == 1:
                ax.text(j + 0.5, i + 0.52, "✓", ha="center", va="center", color="white", fontsize=9)
    ax.set_xlim(0, len(mechs)); ax.set_ylim(len(designs), 0)
    ax.set_xticks(np.arange(len(mechs)) + 0.5); ax.set_xticklabels(mechs, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(designs)) + 0.5); ax.set_yticklabels(designs, fontsize=8)
    ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=C[0], label="included"),
                       Patch(facecolor="white", edgecolor=C[0], hatch="////", label="included, no measurable benefit")],
              loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=8, frameon=False)
    savefig(fig, "fig1_mechanism_matrix", FIG)


def design_tables(hp, mon):
    t1 = [["Prompt x, mask m", "sanitiser (normal world)", "≈ Stage 1-3 time", "A_kern"],
          ["Sanitised prompt x~", "sanitiser (normal world)", "≈ Stage 1-3 time", "A_kern"],
          ["Embeddings E", "sanitiser (normal world)", "until Stage 3", "A_kern"],
          ["Ciphertext E*", "shared buffer", "transfer only", "all (ciphertext only)"],
          ["Activations, logits", "secure heap", "generation", "none in scope"],
          ["KV cache, n ≤ 512", "secure heap", "generation", "none in scope"],
          ["KV pages, n > 512", "normal world, AES-GCM", "generation", "all (ciphertext + access pattern)"],
          ["Output y", "host app (normal world)", "application", "A_API, A_mem"]]
    save_table("table1_buffers", ["Buffer", "Location", "Lifetime", "Readable by"], t1, TAB,
               "Buffer residency on the native TEE path (as modelled by secure.Enclave and simulation.Env).")
    H = hp.as_dict()
    names = {"epsilon": "Per-prompt DP budget ε", "cell_size": "Candidate-cell size K_c", "t_sch": "Schedule temperature T_sch",
             "tau_sigma": "Sensitivity threshold τ_σ", "alpha": "Sensitivity weight α", "beta": "Sensitivity weight β",
             "l_frag": "Fragment target length L_frag", "lambda_co": "Co-sensitivity penalty λ_co",
             "kl_tau0": "KL threshold (init.) τ0", "kl_ema": "KL EMA rate λ_KL", "monitor_window": "Monitor window W",
             "slot_percentile": "Constant-time slot (percentile of decode latency)"}
    save_table("table2_hyperparameters", ["Parameter", "Value"], [[names[k], H[k]] for k in names], TAB,
               "Hyperparameters (from the paper's Table 2) used in every run.")
    t4 = [["A-Sfx", "Suffix extraction", "output tokens, face value", "simulated channel (echo rate)"],
          ["A-Inv", "LM inversion", "output tokens + Bayesian inversion of the mechanism", "simulated channel"],
          ["A-KV", "KV-cache scrape", "normal-world KV memory", "simulated memory view (secure.Enclave)"],
          ["A-Act", "Embedding probe", "embedding / activation buffers, NN inversion with noise", "simulated"],
          ["A-Tim", "Timing (prefix-cache hit)", "per-probe decode latency, constant-time slot", "simulated latency model"],
          ["A-Adapt", "Adaptive multi-query", f"T re-submissions, posterior accumulation, KL monitor (detection {mon['detection']:.2f})",
           "simulated black-box"]]
    save_table("table3_attacks", ["ID", "Attack", "What the adversary observes", "Reproduction"], t4, TAB,
               "Attacks and how this package reproduces them.")
    save_table("supp_monitor", ["Metric", "Value"],
               [["Detection (injected / probing)", f"{100 * mon['detection']:.1f}%"],
                ["False positives (benign)", f"{100 * mon['false_positive']:.1f}%"],
                ["Detection under workload drift (FP held at target)", f"{100 * mon['detection_drift']:.1f}%"]],
               TAB, "KL-divergence monitor on the synthetic output-distribution model.")


if __name__ == "__main__":
    main()
