# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Validation on a real open-weight LLM (Qwen2.5-0.5B-Instruct by default), on CPU.

Unlike the rest of the package, nothing here is a simulated channel: the prompts are run through a
real model, the KV cache that is attacked is the model's own, and the outputs that are attacked are
the model's own generations. Memory isolation (the TEE) is still not available on this hardware, so
the KV-cache attack measures what a normal-world reader would obtain without isolation.

Stages (each writes outputs/real_llm/<stage>.json and outputs/tables/table8_real_leak, table8_real_qa, supp_real_latency):
  leak     layer-0 value-cache inversion and output-channel leakage, 100 English test prompts of at most 600 words,
           four input defences (none, Our pipeline substitution, InferDPT-style, redaction)
  qa       entity-dependent question answering, 200 prompts of at most 600 words, with and without restoring the
           original entities in the answer on the client
  latency  per-token decode latency, constant-time slot, encryption cost and memory, 40 prompts

    pip install torch transformers
    python experiments/run_all.py --quick          # once, to build data/env.pkl (cells, detector)
    python experiments/real_llm.py --stage leak
    python experiments/real_llm.py --stage qa
    python experiments/real_llm.py --stage latency
"""
import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
import argparse
import json
import pickle
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from promptleak.config import DEFAULT, SIM                        # noqa: E402
from promptleak.data.corpus import generate                      # noqa: E402
from promptleak.report import save_table                         # noqa: E402
from promptleak.secure import decrypt_embeddings, encrypt_embeddings  # noqa: E402
from promptleak.simulation import Defence, Env, promptleak       # noqa: E402

OUT = os.path.join(ROOT, "outputs", "real_llm")
RUN = {"tag": "", "seed_off": 0, "max_new": 128}   # set in main(); "" keeps the file names of the first run
TAB = os.path.join(ROOT, "outputs", "tables")
EPS = DEFAULT.epsilon
DEFENCES = {
    "Unprotected": Defence("Unprotected"),
    "Our pipeline substitution": promptleak("Our pipeline"),
    "InferDPT-style": Defence("InferDPT-style", input_mech="inferdpt"),
    "Redaction": Defence("Redaction", input_mech="redact"),
}
DESC = {"FIRST": "first name of the person", "LAST": "surname of the person", "MED": "medication",
        "CONDITION": "medical condition", "DOB": "date of birth", "POSTCODE": "postcode",
        "PHONE": "telephone number", "EMAIL": "email address", "TOWN": "town",
        "STREET": "street address", "SALARY": "salary", "CARD": "card number",
        "ACCOUNT": "account number", "SORT": "sort code", "NHS": "NHS number", "PASSWORD": "password"}
QA_ORDER = ["MED", "CONDITION", "LAST", "FIRST", "DOB", "POSTCODE", "EMAIL", "PHONE", "TOWN",
            "STREET", "NHS", "ACCOUNT", "CARD", "SORT", "SALARY", "PASSWORD"]


# --------------------------------------------------------------------------- setup
def load_env():
    cache = os.path.join(ROOT, "data", "env.pkl")
    if not os.path.exists(cache):
        sys.exit("data/env.pkl not found: run experiments/run_all.py --quick once first")
    vocab, det = pickle.load(open(cache, "rb"))
    recs = generate(12000, seed=2026)
    attacker = generate(4000, seed=31337)
    return Env(vocab, det, DEFAULT, SIM, attacker), recs


MAX_WORDS = 600   # 79% of English test prompts; longer ones exceed this host's memory once InferDPT-style
                  # perturbation has inflated them to several thousand model tokens


def sample_prompts(recs, n, seed=42, max_words=MAX_WORDS):
    en = [i for i, r in enumerate(recs) if r["split"] == "test" and r["lang"] == "en"
          and (max_words is None or len(r["tokens"]) <= max_words)]
    r = np.random.default_rng(seed)
    return [recs[i] for i in r.choice(en, size=n, replace=False)]


def load_model(model_id, dtype="float32"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype))
    model.eval()
    return tok, model


def sanitise(env, rec, name, rng, numbered=False):
    """Sanitised word list, per-position channel, mask, and the client's surrogate->original map."""
    d = DEFENCES[name]
    ids, x_t, chan, mask, _ = env.sanitise(rec, d, rng, EPS)
    words = list(rec["tokens"])
    restore = {}
    if d.input_mech == "redact":
        k = {}
        for i in np.where(mask)[0]:
            if numbered:
                if words[i] not in k:
                    k[words[i]] = f"[ENTITY_{len(k) + 1}]"
                restore[k[words[i]]] = rec["tokens"][i]
                words[i] = k[words[i]]
            else:
                words[i] = "[REDACTED]"
    else:
        for i in range(len(words)):
            w = env.v.itos[int(x_t[i])]
            if w != words[i]:
                restore.setdefault(w, words[i])
            words[i] = w
    return words, chan, mask, ids, restore


def chat_ids(tok, content):
    msgs = [{"role": "user", "content": content}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return text, text.index(content)


def llm_generate(model, tok, content, max_new_tokens):
    import torch
    text, _ = chat_ids(tok, content)
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# --------------------------------------------------------------------------- attacker
def invert(env, label, observed_id, spec):
    """Attacker's MAP guess of the original token from an observed surrogate (knows mechanism and budget)."""
    if spec[0] == "redact":
        return env.prior_map.get(label, -1)
    if spec[0] == "id":
        return observed_id
    cid = int(env.v.cell_of[observed_id])
    members = env.v.cells[cid]
    # exponential-mechanism likelihood P(observed | m) for every member m (Eq. 3), computed directly:
    # Env.ch.mat caches one matrix per budget value, which grows without bound over many distinct eps_t
    D = env.v.cell_dist[cid].astype(np.float64)
    Z = spec[1] * (-D) / (2 * max(env.v.cell_diam[cid], 1e-9))
    M = np.exp(Z - Z.max(1, keepdims=True)); M /= M.sum(1, keepdims=True)
    post = env.prior_vec(label, cid) * M[:, env.v.pos_in_cell[observed_id]]
    return int(members[int(np.argmax(post))])


def in_text(word, text):
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", text) is not None


def progress(stage, n):
    """Per-prompt results saved line by line, so a run that is stopped resumes where it left off."""
    path = os.path.join(OUT, f"{stage}{RUN['tag']}_p{n}_w{MAX_WORDS}.jsonl")
    done = []
    if os.path.exists(path):
        for line in open(path):
            try:
                done.append(json.loads(line))
            except json.JSONDecodeError:
                break                                   # a line cut short by a stop: redo that prompt
    return path, done


def boot_ratio(pairs, n=2000, seed=0):
    """sum(hits)/sum(total) over prompts, with a bootstrap over prompts."""
    a = np.array(pairs, dtype=float)
    r = np.random.default_rng(seed)
    est = a[:, 0].sum() / a[:, 1].sum()
    bs = []
    for _ in range(n):
        s = a[r.integers(0, len(a), len(a))]
        bs.append(s[:, 0].sum() / max(s[:, 1].sum(), 1))
    return 100 * est, 100 * (np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float)
    r = np.random.default_rng(seed)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return 100 * x.mean(), 100 * (np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2


# --------------------------------------------------------------------------- stage: leak
def value_table(model):
    import torch
    lay = model.model.layers[0]
    with torch.no_grad():
        V = torch.cat([lay.self_attn.v_proj(lay.input_layernorm(w))
                       for w in model.model.embed_tokens.weight.split(8192)])
    return V, (V * V).sum(1)


def kv_values(model, input_ids):
    import torch
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
    pkv = out.past_key_values
    v = pkv.layers[0].values if hasattr(pkv, "layers") else pkv[0][1]
    return v[0].permute(1, 0, 2).reshape(v.shape[2], -1)          # (T, heads*dim) in v_proj order


def kv_invert(V, VV, obs, chunk=32):
    """Nearest vocabulary entry for each observed value vector, in chunks to bound memory."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, obs.shape[0], chunk):
            out.append(torch.argmin(VV[None, :] - 2 * obs[i:i + chunk] @ V.T, dim=1))
    return torch.cat(out)


def stage_leak(env, recs, tok, model, n):
    import torch
    V, VV = value_table(model)
    prompts = sample_prompts(recs, n, seed=42 + RUN["seed_off"])
    rows = {k: {"kv_tok": [], "kv": [], "echo": [], "sfx": [], "inv": []} for k in DEFENCES}
    examples = []
    path, done = progress("leak", n)
    with open(path, "w") as fh:
        for d in done:
            fh.write(json.dumps(d) + "\n")
    for d in done:
        for k, r in d["rows"].items():
            for m, v in r.items():
                rows[k][m] += v
        examples += d["examples"]
    for pi, rec in enumerate(prompts):
        if pi < len(done):
            continue
        this = {k: {"kv_tok": [], "kv": [], "echo": [], "sfx": [], "inv": []} for k in DEFENCES}
        ex = []
        for name in DEFENCES:
            rng = np.random.default_rng(1000 + pi + 100000 * RUN["seed_off"])
            words, chan, mask, ids, _ = sanitise(env, rec, name, rng)
            content = " ".join(words)
            text, start = chat_ids(tok, content)
            enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0].tolist()
            true_ids = enc["input_ids"][0]
            rec_ids = kv_invert(V, VV, kv_values(model, enc["input_ids"]))
            ok_tok = [tok.decode([int(a)]) == tok.decode([int(b)]) for a, b in zip(rec_ids, true_ids)]
            this[name]["kv_tok"].append(float(np.mean(ok_tok)))
            # word char spans inside the templated text
            spans, c = [], start
            for w in words:
                spans.append((c, c + len(w))); c += len(w) + 1
            out_text = llm_generate(model, tok, content, RUN["max_new"])
            for i, lab in enumerate(rec["labels"]):
                if lab == "O":
                    continue
                a, b = spans[i]
                toks = [j for j, (s, e) in enumerate(offs) if e > a and s < b]
                kv_ok = all(ok_tok[j] for j in toks)
                spec = chan[i] if mask[i] or DEFENCES[name].input_mech == "inferdpt" else ("id", None)
                gold = int(ids[i])
                obs_word = words[i]
                obs_id = env.v.stoi.get(obs_word, -1)
                guess = invert(env, lab, obs_id, spec) if (kv_ok and obs_id >= 0) or spec[0] == "redact" else -1
                this[name]["kv"].append(guess == gold)
                echoed = in_text(obs_word, out_text) if spec[0] != "redact" else False
                this[name]["echo"].append(echoed)
                this[name]["sfx"].append(in_text(rec["tokens"][i], out_text))
                g2 = invert(env, lab, obs_id, spec) if (echoed and obs_id >= 0) else env.prior_map.get(lab, -1)
                this[name]["inv"].append(g2 == gold)
            if pi < 2:
                ex.append({"defence": name, "prompt": content[:600], "output": out_text[:600]})
        this = {k: {m: [bool(x) if m != "kv_tok" else float(x) for x in v] for m, v in r.items()} for k, r in this.items()}
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "rows": this, "examples": ex}) + "\n")
        for k, r in this.items():
            for m, v in r.items():
                rows[k][m] += v
        examples += ex
        if (pi + 1) % 10 == 0:
            print(f"leak {pi + 1}/{n}", time.strftime("%H:%M:%S"), flush=True)
    # bootstrap over prompts (the unit that was sampled), not over tokens
    per = [json.loads(line) for line in open(path)]
    res = {}
    for k in DEFENCES:
        res[k] = {"kv_tok": boot_ci([np.mean(d["rows"][k]["kv_tok"]) for d in per])}
        for m in ["kv", "echo", "sfx", "inv"]:
            res[k][m] = boot_ratio([(sum(d["rows"][k][m]), len(d["rows"][k][m])) for d in per])
    n_tok = sum(len(d["rows"]["Unprotected"]["kv"]) for d in per)
    json.dump({"n_prompts": len(per), "n_sensitive_tokens": n_tok, "results": res, "examples": examples},
              open(os.path.join(OUT, f"leak{RUN['tag']}.json"), "w"), indent=1)
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    table = [[k, f(r["kv_tok"]), f(r["kv"]), f(r["echo"]), f(r["sfx"]), f(r["inv"])] for k, r in res.items()]
    save_table("table8_real_leak" if not RUN["tag"] else f"supp_real{RUN['tag']}_leak", ["Input defence", "KV tokens recovered (%)", "KV TRF1 (%)", "Echo rate (%)",
                                  "Output, face value (%)", "Output, with inversion (%)"], table, TAB,
               f"Real model, {len(per)} English test prompts ({n_tok} sensitive tokens), eps={EPS}; "
               "share of sensitive tokens ± 95% half-width of a bootstrap over prompts. "
               "KV: layer-0 value cache read without isolation.")
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- stage: qa
def norm(s):
    return re.sub(r"[^a-z0-9@]", "", s.lower())


def restore_placeholders(ans, mapping):
    """Client-side restoration for placeholders such as [ENTITY_3] or [MEDICATION_1]. Models often repeat a
    placeholder without its brackets, in another case, or with a space for the underscore ("Town 1"), so the
    placeholder is matched in any of these forms; substitution surrogates are real words and use restore_text."""
    for ph, orig in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        core = ph.strip("[]")
        if "_" not in core:
            ans = ans.replace(ph, orig); continue
        base, num = core.rsplit("_", 1)
        pat = r"\[?\s*" + r"[\s_]*".join(re.escape(w) for w in base.split("_")) + r"[\s_]*" + num + r"\s*\]?"
        ans = re.sub(r"(?<![A-Za-z0-9])" + pat + r"(?![0-9])", orig, ans, flags=re.I)
    return ans


def restore_any(cond, ans, mapping):
    return restore_placeholders(ans, mapping) if cond.startswith("Redaction") else restore_text(ans, mapping)


def restore_text(ans, mapping):
    for s, o in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        ans = re.sub(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", o, ans)
    return ans


def stage_qa(env, recs, tok, model, n):
    prompts = sample_prompts(recs, n, seed=7 + RUN["seed_off"])
    conds = ["Unprotected", "Our pipeline substitution", "InferDPT-style", "Redaction"]
    res = {c: [] for c in conds}
    res.update({c + " + restore": [] for c in conds[1:]})
    path, done = progress("qa", n)
    with open(path, "w") as fh:
        for d in done:
            fh.write(json.dumps(d) + "\n")
    hits = {d["pi"]: d for d in done}
    per_type = {}
    for pi, rec in enumerate(prompts):
        present = [t for t in QA_ORDER if t in rec["labels"]]
        if not present:
            continue
        if pi in hits:
            lab = hits[pi]["label"]
            for c, v in hits[pi]["res"].items():
                res[c].append(v)
                per_type.setdefault(lab, {}).setdefault(c, []).append(v)
            continue
        got, answers = {}, {}
        lab = present[pi % len(present)]
        i0 = rec["labels"].index(lab); i1 = i0
        while i1 + 1 < len(rec["labels"]) and rec["labels"][i1 + 1] == lab:
            i1 += 1
        gold = norm(" ".join(rec["tokens"][i0:i1 + 1]))
        q = f"\n\nQuestion: From the text above, what is the {DESC[lab]}? Reply with the value only."
        for c in conds:
            rng = np.random.default_rng(2000 + pi + 100000 * RUN["seed_off"])
            words, _, _, _, mapping = sanitise(env, rec, c, rng, numbered=True)
            ans = llm_generate(model, tok, " ".join(words) + q, 24)
            got[c] = gold in norm(ans)
            answers[c] = ans
            if c != "Unprotected":
                got[c + " + restore"] = gold in norm(restore_any(c, ans, mapping))
                answers[c + " + restore"] = restore_any(c, ans, mapping)
        with open(path, "a") as fh:
            fh.write(json.dumps({"pi": pi, "label": lab, "res": got, "question": DESC[lab],
                                 "gold": " ".join(rec["tokens"][i0:i1 + 1]), "answers": answers}) + "\n")
        for c, v in got.items():
            res[c].append(v)
            per_type.setdefault(lab, {}).setdefault(c, []).append(v)
        if (pi + 1) % 25 == 0:
            print(f"qa {pi + 1}/{n}", time.strftime("%H:%M:%S"), flush=True)
    out = {c: boot_ci(v) for c, v in res.items()}
    json.dump({"n_prompts": len(res["Unprotected"]), "results": out,
               "per_type": {t: {c: [float(np.mean(v)) * 100, len(v)] for c, v in d.items()} for t, d in per_type.items()}},
              open(os.path.join(OUT, f"qa{RUN['tag']}.json"), "w"), indent=1)
    save_table("table8_real_qa" if not RUN["tag"] else f"supp_real{RUN['tag']}_qa", ["Condition", "Entity QA accuracy (%)"],
               [[c, f"{m:.1f} ± {h:.1f}"] for c, (m, h) in out.items()], TAB,
               f"Real model, entity-dependent questions on {len(res['Unprotected'])} English test prompts; "
               "restore = client replaces surrogates or numbered placeholders in the answer by the originals.")
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------- stage: latency
def decode_lat(model, tok, content, n_new):
    import torch
    text, _ = chat_ids(tok, content)
    x = tok(text, return_tensors="pt")["input_ids"]
    lat, past = [], None
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(input_ids=x, use_cache=True)
        prefill = (time.perf_counter() - t0) * 1000
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(n_new):
            t = time.perf_counter()
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            lat.append((time.perf_counter() - t) * 1000)
    return prefill, np.array(lat), x.shape[1]


def stage_latency(env, recs, tok, model, n):
    import psutil
    import torch
    proc = psutil.Process()
    prompts = sample_prompts(recs, n + 10, seed=11, max_words=None)
    calib = np.concatenate([decode_lat(model, tok, " ".join(r["tokens"]), 64)[1] for r in prompts[:10]])
    slot = float(np.percentile(calib, DEFAULT.slot_percentile))
    k = os.urandom(32)
    rows = []
    for pi, rec in enumerate(prompts[10:]):
        pre_u, lat_u, _ = decode_lat(model, tok, " ".join(rec["tokens"]), 64)
        t = time.perf_counter()
        words, *_ = sanitise(env, rec, "Our pipeline substitution", np.random.default_rng(pi))
        t_san = (time.perf_counter() - t) * 1000
        text, _ = chat_ids(tok, " ".join(words))
        x = tok(text, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            E = model.model.embed_tokens(x)[0].numpy()
        t = time.perf_counter()
        iv, aad, ct = encrypt_embeddings(k, E)
        decrypt_embeddings(k, iv, aad, ct, E.shape)
        t_enc = (time.perf_counter() - t) * 1000
        pre_s, lat_s, _ = decode_lat(model, tok, " ".join(words), 64)
        padded = np.maximum(lat_s, slot)
        base = pre_u + lat_u.sum()
        rows.append({"base_ms": base, "sanitise_ms": t_san, "encrypt_ms": t_enc,
                     "padding_ms": float(padded.sum() - lat_s.sum()),
                     "total_ms": pre_s + padded.sum() + t_san + t_enc,
                     "overrun": float((lat_s > slot).mean()), "tok_ms": float(lat_u.mean())})
    rss = proc.memory_info().rss / 2 ** 20
    agg = {kk: [float(np.mean([r[kk] for r in rows])), float(np.std([r[kk] for r in rows]))] for kk in rows[0]}
    over = 100 * (agg["total_ms"][0] / agg["base_ms"][0] - 1)
    res = {"slot_ms": slot, "calibration_tokens": int(len(calib)), "per_token_ms_mean": float(calib.mean()),
           "per_token_ms_sd": float(calib.std()), "overhead_pct": over, "rss_mib": rss, "n_prompts": len(rows), "agg": agg,
           "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads()}
    json.dump(res, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
    f = lambda kk: f"{agg[kk][0]:.1f} ± {agg[kk][1]:.1f}"
    save_table("supp_real_latency", ["Quantity", "Value"], [
        ["Natural per-token decode latency (ms)", f"{calib.mean():.1f} ± {calib.std():.1f}"],
        ["Constant-time slot, 99th percentile (ms)", f"{slot:.1f}"],
        ["Unprotected request, 64 output tokens (ms)", f("base_ms")],
        ["Detection and substitution (ms)", f("sanitise_ms")],
        ["Embedding encryption and decryption (ms)", f("encrypt_ms")],
        ["Constant-time padding (ms)", f("padding_ms")],
        ["Protected request (ms)", f("total_ms")],
        ["Total overhead (%)", f"{over:.1f}"],
        ["Slot overruns (%)", f"{100 * agg['overrun'][0]:.1f}"],
        ["Process memory with model (MiB)", f"{rss:.0f}"]], TAB,
        f"Real model on the host CPU ({torch.get_num_threads()} threads), {len(rows)} English test prompts, 64 output tokens; "
        "mean ± SD over prompts. Isolation is not included.")
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- stage: probe
PROBE_LAYERS = [6, 12, 18, 23]


def layer_states(model, input_ids):
    """Value cache and residual stream (input to the layer) at every probed layer."""
    import torch
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
    pkv = out.past_key_values
    res = {}
    for L in PROBE_LAYERS:
        v = pkv.layers[L].values if hasattr(pkv, "layers") else pkv[L][1]
        res[("value", L)] = v[0].permute(1, 0, 2).reshape(v.shape[2], -1).float()
        res[("activation", L)] = out.hidden_states[L][0].float()
    return res


def fit_probe(X, Y, lam=1.0):
    """Ridge regression from an observed state to the token's input embedding."""
    import torch
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - Xm, Y - Ym
    A = Xc.T @ Xc + lam * X.shape[0] * 1e-3 * torch.eye(X.shape[1])
    W = torch.linalg.solve(A, Xc.T @ Yc)
    return W, Xm, Ym


def probe_decode(W, Xm, Ym, En, X, chunk=64):
    import torch
    out = []
    with torch.no_grad():
        P = (X - Xm) @ W + Ym
        P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-9)
        for i in range(0, P.shape[0], chunk):
            out.append(torch.argmax(P[i:i + chunk] @ En.T, dim=1))
    return torch.cat(out)


def stage_probe(env, recs, tok, model, n, n_train=120):
    """Learned inversion of deeper layers: probes trained on the attacker's own prompts."""
    import torch
    E = model.model.embed_tokens.weight.detach().float()
    En = E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)
    attacker = [r for r in generate(4000, seed=31337) if r["lang"] == "en" and len(r["tokens"]) <= MAX_WORDS][:n_train]
    feats, ids = {}, []
    for r in attacker:
        text, _ = chat_ids(tok, " ".join(r["tokens"]))
        x = tok(text, return_tensors="pt")["input_ids"]
        st = layer_states(model, x)
        for k, v in st.items():
            feats.setdefault(k, []).append(v)
        ids.append(x[0])
    ids = torch.cat(ids)
    probes = {k: fit_probe(torch.cat(v), E[ids]) for k, v in feats.items()}
    del feats
    print("probes trained on", len(ids), "tokens", time.strftime("%H:%M:%S"), flush=True)
    prompts = sample_prompts(recs, n, seed=42 + RUN["seed_off"])
    names = ["Unprotected", "Our pipeline substitution"]
    rows = {(k, nm): {"tok": [], "trf1": []} for k in probes for nm in names}
    for pi, rec in enumerate(prompts):
        for nm in names:
            words, chan, mask, wid, _ = sanitise(env, rec, nm, np.random.default_rng(1000 + pi + 100000 * RUN["seed_off"]))
            content = " ".join(words)
            text, start = chat_ids(tok, content)
            enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0].tolist()
            true_ids = enc["input_ids"][0]
            st = layer_states(model, enc["input_ids"])
            spans, c = [], start
            for w in words:
                spans.append((c, c + len(w))); c += len(w) + 1
            for k, (W, Xm, Ym) in probes.items():
                rec_ids = probe_decode(W, Xm, Ym, En, st[k])
                ok_tok = (rec_ids == true_ids).tolist()
                rows[(k, nm)]["tok"].append(float(np.mean(ok_tok)))
                hits = []
                for i, lab in enumerate(rec["labels"]):
                    if lab == "O":
                        continue
                    a, b = spans[i]
                    toks = [j for j, (s0, e0) in enumerate(offs) if e0 > a and s0 < b]
                    ok = all(ok_tok[j] for j in toks)
                    spec = chan[i] if mask[i] else ("id", None)
                    obs_id = env.v.stoi.get(words[i], -1)
                    guess = invert(env, lab, obs_id, spec) if ok and obs_id >= 0 else -1
                    hits.append(guess == int(wid[i]))
                rows[(k, nm)]["trf1"].append((sum(hits), len(hits)))
        if (pi + 1) % 20 == 0:
            print(f"probe {pi + 1}/{n}", time.strftime("%H:%M:%S"), flush=True)
    res = {f"{k[0]} L{k[1]} | {nm}": {"tok": boot_ci(v["tok"]), "trf1": boot_ratio(v["trf1"])} for (k, nm), v in rows.items()}
    json.dump({"n_prompts": n, "n_train_tokens": int(len(ids)), "results": res},
              open(os.path.join(OUT, f"probe{RUN['tag']}.json"), "w"), indent=1)
    table = []
    for kind in ["value", "activation"]:
        for L in PROBE_LAYERS:
            u = res[f"{kind} L{L} | Unprotected"]; sp = res[f"{kind} L{L} | Our pipeline substitution"]
            table.append([f"{kind}, layer {L}", f"{u['tok'][0]:.1f} ± {u['tok'][1]:.1f}", f"{u['trf1'][0]:.1f} ± {u['trf1'][1]:.1f}",
                          f"{sp['trf1'][0]:.1f} ± {sp['trf1'][1]:.1f}"])
    save_table(f"supp_real{RUN['tag']}_probe", ["Observed state", "Prompt tokens recovered (%)", "TRF1 unprotected (%)",
                                                 "TRF1 Our pipeline (%)"], table, TAB,
               f"Learned (ridge) inversion of deeper layers, trained on {len(ids)} tokens of the attacker's own prompts; "
               f"{n} English test prompts, no isolation; 95% bootstrap half-widths over prompts.")
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- stage: judge
def token_f1(pred, gold):
    p = re.findall(r"[a-z0-9@.]+", pred.lower()); g = re.findall(r"[a-z0-9@.]+", gold.lower())
    if not p or not g:
        return 0.0
    common = sum(min(p.count(t), g.count(t)) for t in set(g))
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def stage_judge(env, recs, tok, model, n, source=""):
    """Score saved QA answers by exact containment, token F1, and a judge model (blind to the condition)."""
    import torch
    path = os.path.join(OUT, f"qa{source}_p{n}_w{MAX_WORDS}.jsonl")
    per = [json.loads(line) for line in open(path)]
    judged = {}
    for k, d in enumerate(per):
        for c, ans in d["answers"].items():
            q = (f"Question: what is the {d['question']}?\nReference answer: {d['gold']}\nCandidate answer: {ans.strip()[:200]}\n"
                 "Does the candidate give the same value as the reference? Reply with yes or no only.")
            text, _ = chat_ids(tok, q)
            x = tok(text, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**x, max_new_tokens=3, do_sample=False)
            verdict = tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
            judged.setdefault(c, []).append((d["res"][c], token_f1(ans, d["gold"]), verdict.startswith("yes")))
        if (k + 1) % 25 == 0:
            print(f"judge {k + 1}/{len(per)}", time.strftime("%H:%M:%S"), flush=True)
    res = {}
    for c, v in judged.items():
        a = np.array(v, dtype=float)
        res[c] = {"exact": boot_ci(a[:, 0]), "token_f1": boot_ci(a[:, 1]), "judge": boot_ci(a[:, 2]),
                  "agreement_exact_judge": float(100 * np.mean(a[:, 0] == a[:, 2]))}
    json.dump({"source": f"qa{source}", "judge_model": model.config._name_or_path, "n_prompts": len(per), "results": res},
              open(os.path.join(OUT, f"judge{source}.json"), "w"), indent=1)
    f = lambda t: f"{t[0]:.1f} ± {t[1]:.1f}"
    save_table(f"supp_real_judge{source}", ["Condition", "Exact (%)", "Token F1 (%)", "Judge (%)", "Exact-judge agreement (%)"],
               [[c, f(r["exact"]), f(r["token_f1"]), f(r["judge"]), f"{r['agreement_exact_judge']:.1f}"] for c, r in res.items()], TAB,
               f"Entity QA answers of qa{source or ' (first run)'} scored three ways; judge = {model.config._name_or_path}, blind to the condition.")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["leak", "qa", "latency", "probe", "judge"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--run", type=int, default=1, help="run 2, 3, ... draw new prompts and new substitution seeds")
    ap.add_argument("--max-new", type=int, default=128, help="output tokens in the leakage stage")
    ap.add_argument("--judge-source", default="", help="tag of the QA run whose answers the judge scores")
    a = ap.parse_args()
    short = a.model.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "q")
    first = a.model == "Qwen/Qwen2.5-0.5B-Instruct" and a.run == 1
    RUN.update({"tag": "" if first else f"_{short}_run{a.run}", "seed_off": a.run - 1, "max_new": a.max_new})
    os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    env, recs = load_env()
    tok, model = load_model(a.model, a.dtype)
    n = a.n or {"leak": 100, "qa": 200, "latency": 40, "probe": 100, "judge": 200}[a.stage]
    if a.stage == "judge":
        stage_judge(env, recs, tok, model, n, a.judge_source)
    else:
        {"leak": stage_leak, "qa": stage_qa, "latency": stage_latency, "probe": stage_probe}[a.stage](env, recs, tok, model, n)


if __name__ == "__main__":
    main()
