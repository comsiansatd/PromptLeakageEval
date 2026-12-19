# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Robustness and design-alternative experiments (deterministic; about 15 minutes on 2 cores).

Writes to outputs/tables:
  fig4_data_attacker_strength   six-attack mean TRF1 of every defence under a weaker and a stronger
                          simulated attacker, with the rank correlation of the defence ordering
  table6_redaction           placeholder redaction of detected tokens instead of DP substitution
  supp_matched_budget      InferDPT-style at Our pipeline's per-token budgets
  table6_typed_cells         Our pipeline with cells built per identifier type (idealised typed lexicon)
  table6_typed_cells_by_type per-type leakage and cell cardinality with typed cells
  supp_monitor_curve       output-monitor detection rate at several false-positive rates
  supp_detector            detector precision / recall / F1 and recall under single-character typos

    python experiments/revision.py
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    # fix the OpenBLAS CPU kernel so that k-means cells, and hence every digit, match across x86 CPUs
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import multiprocessing as mp
import os
import sys
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import experiments.run_all as RA                                          # noqa: E402
from promptleak.config import DEFAULT, SIM, SEEDS                         # noqa: E402
from promptleak.data.corpus import generate, utility_tasks                # noqa: E402
from promptleak.detector import Detector                                  # noqa: E402
from promptleak.report import ci95, fmt, save_table                       # noqa: E402
from promptleak.runtime import evaluate_monitor                           # noqa: E402
from promptleak.simulation import (ATTACKS, Defence, Env, lcs_f1, promptleak,  # noqa: E402
                                   standard_defences, utility)
from promptleak.vocab import Vocab                                        # noqa: E402

TAB = os.path.join(ROOT, "outputs", "tables")
N_EVAL = 600
SP = "Our pipeline (native TEE model)"

# Simulated attacker strength. "default" is config.SimParams; the other two were chosen once,
# before running, as a uniformly weaker and a uniformly stronger observer.
LEVELS = {
    "weak": dict(echo_rate=0.60, inversion_rate=0.65, kv_inversion_rate=0.75, act_noise=0.70,
                 tee_only_window_catch=0.10, timing_hit_gain_ms=0.75),
    "default": {},
    "strong": dict(echo_rate=0.95, inversion_rate=0.97, kv_inversion_rate=1.00, act_noise=0.15,
                   tee_only_window_catch=0.40, timing_hit_gain_ms=3.00),
}


class TypedVocab(Vocab):
    """Cells built per (shape class, identifier type), so a cell holds values of one type only."""

    def __init__(self, tokens, lexicon, **kw):
        self._lex = lexicon
        super().__init__(tokens, **kw)

    def _build_cells(self, K, seed):
        self.shape_cls = self.cls
        self.cls = np.array([f"{c}|{self._lex.get(t, 'O')}" for c, t in zip(self.cls, self.itos)])
        super()._build_cells(K, seed)


def sample(idx, seed, n):
    return list(np.random.default_rng(seed).choice(idx, size=min(n, len(idx)), replace=False))


def run(env, recs, jobs_spec, en, mon, workers=2):
    """jobs_spec: list of (key, defence, eps). Returns {key: {attack: [TRF1 per seed]}} with 'Mean'."""
    RA.ENV, RA.RECS = env, recs
    jobs = [(key, d, sample(en, s, N_EVAL), s, eps, SIM.adapt_T, mon, ATTACKS, True)
            for key, d, eps in jobs_spec for s in SEEDS]
    eps_of = {key: eps for key, _, eps in jobs_spec}
    with mp.get_context("fork").Pool(workers) as pool:
        R = RA.run_jobs(pool, jobs)
    out = {}
    for key, _, _ in jobs_spec:
        per = {a: [RA.trf1_from(R[(key, s, eps_of[key], SIM.adapt_T)], a) for s in SEEDS] for a in ATTACKS}
        per["Mean"] = [float(np.mean([per[a][k] for a in ATTACKS])) for k in range(len(SEEDS))]
        out[key] = per
    return out


def row(name, per):
    return [name] + [fmt(*ci95(per[a])) for a in ATTACKS + ["Mean"]]


def utility_mean(env, tasks, d, eps):
    vals = defaultdict(list)
    for s in SEEDS[:3]:
        u = utility(env, tasks, d, np.random.default_rng(s), eps)
        for k, x in u.items():
            vals[k].append(100 * x)
        vals["mean"].append(100 * np.mean(list(u.values())))
    return {k: float(np.mean(x)) for k, x in vals.items()}


def utility_redact(env, tasks):
    """Proxy utility when every detected token is replaced by a placeholder."""
    acc = defaultdict(list)
    for k, t in enumerate(tasks):
        mask, _ = env.detect({"id": f"util-{k}", "tokens": t["tokens"]})
        toks = ["[REDACTED]" if m else w for w, m in zip(t["tokens"], mask)]
        if t["kind"] == "lookup":
            acc["lookup"].append(float(not mask[t["tokens"].index("is") + 1]))
        elif t["kind"] == "arith":
            acc["arith"].append(float(not any(m for w, m in zip(t["tokens"], mask) if w.isdigit())))
        else:
            acc["summary"].append(lcs_f1(toks, t["tokens"]))
    u = {k: 100 * float(np.mean(x)) for k, x in acc.items()}
    u["mean"] = float(np.mean(list(u.values())))
    return u


def by_type(env, recs, d, en, mon):
    rng = np.random.default_rng(SEEDS[0])
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i in sample(en, SEEDS[0], N_EVAL):
        r = recs[i]
        for lab in sorted({l for l in r["labels"] if l != "O"}):
            sub = dict(r)
            sub["labels"] = [l if l == lab else "O" for l in r["labels"]]
            res = env.attack_record(sub, d, rng, DEFAULT.epsilon, monitor_det=mon)
            for a in ATTACKS:
                agg[lab][a][0] += res[a][0]; agg[lab][a][1] += res[a][2]
    return {lab: {a: 100 * v[a][0] / max(v[a][1], 1) for a in ATTACKS} for lab, v in agg.items()}


def cardinality(v, attacker):
    vals = defaultdict(set)
    for r in attacker:
        for t, lab in zip(r["tokens"], r["labels"]):
            if lab != "O" and t in v.stoi:
                vals[lab].add(v.stoi[t])
    return {lab: float(np.median([sum(1 for m in v.cells[v.cell_of[x]] if int(m) in S) for x in S]))
            for lab, S in vals.items()}


def main():
    os.makedirs(TAB, exist_ok=True)
    hp = DEFAULT
    recs = generate(12000, seed=2026)
    attacker = generate(4000, seed=31337)
    det_train = [r for r in generate(6000, seed=99) if r["lang"] == "en" and r["template"].endswith("-0")]
    tasks = utility_tasks(600)
    toks = [t for r in recs + attacker + det_train for t in r["tokens"]]
    toks += [t for u in utility_tasks(600) for t in u["tokens"]] + [str(i) for i in range(200)]
    vocab = Vocab(toks, d=hp.embed_dim, cell_size=hp.cell_size)
    det = Detector(hp.alpha, hp.beta, hp.tau_sigma).fit(det_train)
    en = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en"]
    mon = evaluate_monitor(seed=0, hp=hp)["detection"]
    RA.log(f"setup done: vocab {len(vocab.itos)} tokens, {len(vocab.cells)} cells, monitor detection {mon:.3f}")

    # ---------------- 1. attacker strength ----------------
    defs = standard_defences(rho_native=SIM.rho_overrun)
    res = {}
    for lvl, over in LEVELS.items():
        env = Env(vocab, det, hp, replace(SIM, **over), attacker)
        res[lvl] = run(env, recs, [(d.name, d, hp.epsilon) for d in defs], en, mon)
        RA.log(f"attacker strength '{lvl}' done")
    means = {lvl: [float(np.mean(res[lvl][d.name]["Mean"])) for d in defs] for lvl in LEVELS}
    ranks = {lvl: (np.argsort(np.argsort(means[lvl])) + 1) for lvl in LEVELS}
    rows = [[d.name] + [fmt(*ci95(res[lvl][d.name]["Mean"])) for lvl in LEVELS] + [int(ranks[lvl][k]) for lvl in LEVELS]
            for k, d in enumerate(defs)]
    rho_w = spearmanr(means["weak"], means["default"])[0]
    rho_s = spearmanr(means["strong"], means["default"])[0]
    save_table("fig4_data_attacker_strength",
               ["Defence", "weak", "default", "strong", "rank weak", "rank default", "rank strong"], rows, TAB,
               f"Six-attack mean TRF1 (%) under a weaker and a stronger simulated attacker ({N_EVAL} prompts x "
               f"{len(SEEDS)} seeds). Spearman rank correlation of the defence ordering with the default: "
               f"weak {rho_w:.3f}, strong {rho_s:.3f}. Levels: {LEVELS}")
    rows = [[lvl] + row("", res[lvl][name])[1:] for name in (SP, "InferDPT-style") for lvl in LEVELS]
    for k, name in enumerate([SP] * 3 + ["InferDPT-style"] * 3):
        rows[k][0] = f"{name} / {rows[k][0]}"
    save_table("fig4_data_by_attack", ["Defence / attacker"] + ATTACKS + ["Mean"], rows, TAB,
               "Per-attack TRF1 (%) of Our pipeline (native TEE model) and InferDPT-style at each attacker strength.")

    # ---------------- 2. redaction, 3. matched budget ----------------
    env = Env(vocab, det, hp, SIM, attacker)
    full = promptleak(SP, rho=SIM.rho_overrun)
    red_tee = replace(full, name="Redaction + TEE and slot", input_mech="redact")
    red = Defence("Redaction only (no TEE)", input_mech="redact")
    idp = Defence("InferDPT-style", input_mech="inferdpt")
    spec = [(SP, full, hp.epsilon), (red_tee.name, red_tee, hp.epsilon), (red.name, red, hp.epsilon)]
    spec += [(f"InferDPT-style, eps_token={e}", idp, e) for e in (0.044, 0.214, 1.5)]
    r2 = run(env, recs, spec, en, mon)
    u_sp = utility_mean(env, tasks, full, hp.epsilon)
    u_red = utility_redact(env, tasks)
    rows = [row(SP, r2[SP]) + [f"{u_sp['mean']:.1f}"],
            row(red_tee.name, r2[red_tee.name]) + [f"{u_red['mean']:.1f}"],
            row(red.name, r2[red.name]) + [f"{u_red['mean']:.1f}"]]
    save_table("table6_redaction", ["Configuration"] + ATTACKS + ["Mean", "Proxy utility (%)"], rows, TAB,
               "Replacing detected tokens by a fixed placeholder instead of a DP surrogate. TRF1 (%), mean ± 95% CI. "
               f"Redaction proxy utility by task: {u_red}; Our pipeline: {u_sp}.")
    rows = []
    for e in (0.044, 0.214, 1.5):
        k = f"InferDPT-style, eps_token={e}"
        u = utility_mean(env, tasks, idp, e)
        rows.append(row(k, r2[k]) + [f"{u['mean']:.1f}"])
    rows.append(row(f"{SP}, eps=1.5 per prompt (median eps_token 0.214)", r2[SP]) + [f"{u_sp['mean']:.1f}"])
    save_table("supp_matched_budget", ["Configuration"] + ATTACKS + ["Mean", "Proxy utility (%)"], rows, TAB,
               "InferDPT-style at per-token budgets equal to Our pipeline's median (0.214) and clinical-dense median "
               "(0.044) per-token budget, and at 1.5. TRF1 (%), mean ± 95% CI.")
    RA.log("redaction and matched budget done")

    # ---------------- 4. cells per identifier type ----------------
    cnt = defaultdict(Counter)
    for r in recs + attacker + det_train:
        for t, l in zip(r["tokens"], r["labels"]):
            cnt[t][l] += 1
    lex = {}
    for t, c in cnt.items():
        lab, n_lab = max(((l, k) for l, k in c.items() if l != "O"), key=lambda x: x[1], default=("O", 0))
        lex[t] = lab if n_lab >= c.get("O", 0) and n_lab > 0 else "O"
    tv = TypedVocab(toks, lex, d=hp.embed_dim, cell_size=hp.cell_size)
    tenv = Env(tv, det, hp, SIM, attacker)
    RA.log(f"typed vocab: {len(tv.cells)} cells")
    r4 = run(tenv, recs, [(SP, full, hp.epsilon), ("PrivacyAsst-style", Defence("PrivacyAsst-style", input_mech="privacyasst"), hp.epsilon)], en, mon)
    u_t = utility_mean(tenv, tasks, full, hp.epsilon)
    rows = [row("Shape cells (paper default)", r2[SP]) + [f"{u_sp['mean']:.1f}"],
            row("Type-aware cells", r4[SP]) + [f"{u_t['mean']:.1f}"],
            row("Type-aware cells, uniform draw (PrivacyAsst-style, no TEE)", r4["PrivacyAsst-style"]) + ["-"]]
    save_table("table6_typed_cells", ["Our pipeline (native TEE model) with"] + ATTACKS + ["Mean", "Proxy utility (%)"], rows, TAB,
               "Cells built per (shape class, identifier type) from an idealised typed lexicon (the generator's "
               f"labels for every vocabulary entry). TRF1 (%), mean ± 95% CI; {len(vocab.cells)} shape cells, {len(tv.cells)} typed cells.")
    bt0, bt1 = by_type(env, recs, full, en, mon), by_type(tenv, recs, full, en, mon)
    c0, c1 = cardinality(vocab, attacker), cardinality(tv, attacker)
    rows = [[lab, f"{c0[lab]:.1f}", f"{c1[lab]:.1f}", f"{bt0[lab]['A-Sfx']:.1f}", f"{bt1[lab]['A-Sfx']:.1f}",
             f"{bt0[lab]['A-Inv']:.1f}", f"{bt1[lab]['A-Inv']:.1f}", f"{bt0[lab]['A-Adapt']:.1f}", f"{bt1[lab]['A-Adapt']:.1f}"]
            for lab in sorted(bt0, key=lambda l: -bt0[l]["A-Inv"])]
    save_table("table6_typed_cells_by_type",
               ["Identifier type", "same-type in cell (shape)", "same-type in cell (typed)", "A-Sfx shape", "A-Sfx typed",
                "A-Inv shape", "A-Inv typed", "A-Adapt shape", "A-Adapt typed"], rows, TAB,
               "Per-type TRF1 (%) of Our pipeline (native TEE model), seed 42, with shape cells and with type-aware cells.")
    RA.log("typed cells done")

    # ---------------- 5. monitor operating curve ----------------
    rows = []
    for fp in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20):
        m = evaluate_monitor(seed=0, hp=hp, target_fp=fp)
        rows.append([f"{100 * fp:.1f}", f"{100 * m['false_positive']:.1f}", f"{100 * m['detection']:.1f}",
                     f"{100 * m['detection_drift']:.1f}"])
    save_table("supp_monitor_curve", ["Target FP (%)", "Measured FP (%)", "Detection (%)", "Detection under drift (%)"],
               rows, TAB, "Output monitor (KL + windowed CUSUM) on the synthetic output model at several thresholds.")

    # ---------------- 6. detector: precision / recall / F1 and typos ----------------
    test = [recs[i] for i in en]
    tp = fp_ = fn = 0
    rng = np.random.default_rng(0)
    hit0 = hit1 = n_typo = 0
    letters = "abcdefghijklmnopqrstuvwxyz"
    for r in test:
        m, _ = det.score(r["tokens"])
        g = np.array([l != "O" for l in r["labels"]])
        tp += int((m & g).sum()); fp_ += int((m & ~g).sum()); fn += int((~m & g).sum())
        toks2, changed = list(r["tokens"]), []
        for i, (t, l) in enumerate(zip(r["tokens"], r["labels"])):
            if l != "O" and t.isalpha() and t.isascii() and len(t) >= 4:
                j = int(rng.integers(1, len(t) - 1))
                c = letters[int(rng.integers(26))]
                if c == t[j].lower():
                    c = letters[(letters.index(c) + 1) % 26]
                toks2[i] = t[:j] + c + t[j + 1:]
                changed.append(i)
        if changed:
            m2, _ = det.score(toks2)
            hit0 += int(m[changed].sum()); hit1 += int(m2[changed].sum()); n_typo += len(changed)
    rec, prec = tp / (tp + fn), tp / (tp + fp_)
    rows = [["All English test prompts", len(test), f"{100 * prec:.1f}", f"{100 * rec:.1f}", f"{200 * prec * rec / (prec + rec):.1f}"],
            ["Alphabetic identifiers, as written (recall only)", n_typo, "-", f"{100 * hit0 / n_typo:.1f}", "-"],
            ["Alphabetic identifiers, one character substituted", n_typo, "-", f"{100 * hit1 / n_typo:.1f}", "-"]]
    save_table("supp_detector", ["Set", "n (prompts / tokens)", "Precision (%)", "Recall (%)", "F1 (%)"], rows, TAB,
               "Detector precision, recall and F1 on all English test prompts, and recall on alphabetic identifier "
               "tokens of length >= 4 before and after one interior character is replaced at random.")
    RA.log("done")


if __name__ == "__main__":
    main()
