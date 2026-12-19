# Reproduction package: Evaluating Differential Privacy and Trusted Execution against Prompt Leakage in Local Large Language Model Inference

Code and data generator for the paper *Evaluating Differential Privacy and Trusted Execution against Prompt Leakage in Local Large Language Model Inference* (R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun; manuscript under journal submission). The current manuscript is in `paper/` (PDF, LaTeX source, and figures).
One command regenerates the corpus, runs every experiment, and writes every table (CSV, Markdown, LaTeX) and figure (PNG, PDF).

Authors: Rayan A. Alsemmeari (King Abdulaziz University), Sheikh Tahir Bakhsh (Cardiff Metropolitan University, corresponding author, sbakhsh@cardiffmet.ac.uk), Noor Zaman Jhanjhi (Sunway University), Mamoona Humayun (Nottingham Trent University).

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, scikit-learn, matplotlib, cryptography
python tests/test_core.py                # mechanism + crypto checks (seconds)
python experiments/run_all.py --quick    # smoke test, ~5 min
python experiments/run_all.py            # full run, 5 seeds x 600 prompts, ~25 min on 2 CPU cores
python experiments/run_all.py --n-eval 2461   # every English test prompt per seed
python experiments/diagnostics.py        # per-type recall, cell cardinality, mechanism flatness (~1 min)
python experiments/revision.py           # attacker-strength sensitivity, redaction, type-aware cells, monitor curve (~8 min)
python experiments/figures_extra.py      # leakage heatmap and attacker-strength figure from the saved tables (seconds)
python experiments/replot_figures.py     # redraw Figs. 1 and 3-7 from saved results (Figs. 6-7 need outputs/logs/raw_results.pkl from run_all.py)
python experiments/recall_matched.py     # main simulation at the detector recall measured on real text (~2 min)
python experiments/schedule_leak.py      # what the budget schedule reveals (~1 min)
python experiments/draw_fig2_architecture.py   # Figure 2, architecture diagram (seconds)

# Real-model validation (Section 5.10); needs: pip install -r requirements-real.txt
python experiments/detector_real.py --n 3000        # detector on real Wikipedia text (Few-NERD), ~1 min
python experiments/real_llm.py --stage latency      # Qwen2.5-0.5B on CPU, ~20 min
python experiments/real_llm.py --stage leak         # KV-cache and output attacks, ~100 min on 2 cores
python experiments/real_llm.py --stage qa           # entity QA with and without restoration, ~25 min
python experiments/real_llm.py --stage probe        # learned inversion of deeper layers and activations, ~20 min
# second model (bfloat16) and second run of the 0.5B model
python experiments/real_llm.py --stage leak --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 50 --max-new 96
python experiments/real_llm.py --stage qa   --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 100
python experiments/real_llm.py --stage leak --run 2 --n 50
python experiments/real_llm.py --stage qa   --run 2
# score saved answers by exact match, token F1 and a judge model
python experiments/real_llm.py --stage judge --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16
python experiments/real_llm.py --stage judge --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 100 --judge-source _q1.5B_run1
# 7B models on a free GPU notebook (Kaggle, 2x T4): build the tasks, run the notebook there, score its output here
python experiments/kaggle_7b_tasks.py build
# Qwen2.5-7B-Instruct: experiments/kaggle_7b.ipynb
python experiments/kaggle_7b_tasks.py score outputs/real_llm/kaggle_7b_results.json.gz _q7B_run1
python experiments/kaggle_7b_tasks.py aggregate outputs/real_llm/kaggle_7b_results.json.gz _q7B_run1
python experiments/real_llm.py --stage judge --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 200 --judge-source _q7B_run1
# Mistral-7B-Instruct-v0.3: experiments/kaggle_mistral7b.ipynb
python experiments/kaggle_7b_tasks.py score outputs/real_llm/kaggle_mistral7b_results.json.gz _mistral7B_run1
python experiments/kaggle_7b_tasks.py aggregate outputs/real_llm/kaggle_mistral7b_results.json.gz _mistral7B_run1
python experiments/real_llm.py --stage judge --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --n 200 --judge-source _mistral7B_run1

# Third review: robustness, typing, real text, statistics
python experiments/review3.py lhs --draws 1000 --n 60    # independent channel sensitivity (Fig. 5), ~70 min
python experiments/review3.py prior                      # attacker priors not taken from the generator, ~4 min
python experiments/review3.py learned                    # type-aware cells from a learned contextual type classifier, ~8 min
python experiments/review3.py cellpred                   # per-type leakage predicted from recall and cells, ~1 min
python experiments/review3.py oracle                     # perfect detector, ~5 min
python experiments/leaderboard.py [--module my_defence]  # per-channel leaderboard; see experiments/example_defence.py
python experiments/typed_placeholders.py --model Qwen/Qwen2.5-0.5B-Instruct --n 200      # typed-placeholder redaction
python experiments/rescore_restoration.py [--judge]     # tolerant restoration of placeholders, re-scores saved answers
python experiments/real_significance.py                  # paired bootstrap and Holm correction for Table 10
# real text (TAB): git clone https://github.com/NorskRegnesentral/text-anonymization-benchmark <dir>
python experiments/tab_detectors.py predict ours <dir>/echr_test.json
python experiments/tab_detectors.py predict gliner <dir>/echr_test.json     # needs gliner (separate environment)
python experiments/tab_detectors.py predict presidio <dir>/echr_test.json   # needs presidio-analyzer, en_core_web_sm
python experiments/tab_detectors.py score <dir>/echr_test.json
# second round on a GPU notebook: 500 prompts, typed placeholders, summarisation
python experiments/kaggle_7b_tasks.py build2      # then run experiments/kaggle_v2_qwen7b.ipynb and kaggle_v2_mistral7b.ipynb
python experiments/kaggle_7b_tasks.py score2 outputs/real_llm/kaggle_v2_qwen7b_results.json.gz _q7B_n500
python experiments/kaggle_7b_tasks.py score2 outputs/real_llm/kaggle_v2_mistral7b_results.json.gz _mistral7B_n500
python experiments/real_significance.py           # paired bootstrap and Holm correction, 7B models at n = 500

# further baselines on the real 0.5B model (first prompts of the Table 11 samples, so results pair with it)
EXTRA_LEAK_LIMIT=50 python experiments/extra_baselines.py --stage leak   # SanText+ and CusText+
EXTRA_QA_LIMIT=100  python experiments/extra_baselines.py --stage qa
EXTRA_LEAK_LIMIT=40 python experiments/dp_prompt.py --stage leak         # DP-Prompt with flan-t5-base
EXTRA_QA_LIMIT=80   python experiments/dp_prompt.py --stage qa

# a stronger detector in the main simulation
python experiments/gliner_pipeline.py predict     # GLiNER environment
python experiments/gliner_pipeline.py run

# independent judge (Phi-3.5-mini) for the 500-prompt answers
python experiments/judge_independent.py build     # then run experiments/kaggle_judge_phi35.ipynb on a GPU
python experiments/judge_independent.py score outputs/real_llm/judge_phi35_results.json.gz

# secure path in OP-TEE on an emulated Arm board: see tee_emulator/README.md
```

Set `OPENBLAS_NUM_THREADS=1` on small machines; the harness runs attack jobs in parallel processes instead.

## What is in the package

| Paper element | Module | Status |
|---|---|---|
| PromptBench-Leak (12,000 prompts, 5 languages, gold token labels) | `promptleak/data/corpus.py` | Implemented; synthetic identifiers only |
| Stage 1: detector, σ = αp + βr (Eq. 1) | `promptleak/detector.py` | Implemented. Default is a CPU token classifier, not DistilBERT |
| Stage 2: fragmentation (Eq. 2) | `promptleak/privacy.py::fragment` | Implemented as greedy contraction over contiguous spans (projective UD case); optional spaCy boundaries |
| Stage 2: cells, exponential mechanism (Eq. 3), schedule (Eq. 4) | `promptleak/vocab.py`, `privacy.py` | Implemented; ε-DP within a cell verified numerically in tests |
| Stage 3: attestation, X25519 + HKDF, AES-256-GCM, zeroisation | `promptleak/secure.py` | Real cryptography; TrustZone isolation modelled in software |
| Stage 4: secure heap, KV eviction with authenticated pages | `promptleak/secure.py::Enclave` | Real AES-GCM paging; isolation simulated; rollback detection tested |
| Stage 4: constant-time slot, KL monitor (CUSUM) | `promptleak/runtime.py` | Slot padding real (busy-wait); monitor run on a synthetic output-distribution model |
| Six attacks, five baselines (Output-noise was named DP-SGD-style in earlier drafts), redaction, ablations | `promptleak/simulation.py` | Simulated observation channels (see below) |
| Latency (Table 10, Fig. 8) | `promptleak/latency.py` | Wall-clock on the host with a NumPy proxy decoder |
| MMLU / GSM8K utility with a real model | `experiments/hf_utility.py` | Written for a device with model weights; **not run here** |

## Outputs

### Where each figure and table of the paper comes from

| Paper | Files in `outputs/` | Written by |
|---|---|---|
| Fig. 1 | `figures/fig1_mechanism_matrix` | `experiments/run_all.py` |
| Fig. 2 | `figures/fig2_architecture` | `experiments/draw_fig2_architecture.py` |
| Fig. 3 | `figures/fig3_leakage_heatmap`; data `tables/fig3_data_trf1`, `fig3_data_effects`, `fig3_data_bootstrap` | `run_all.py`, then `figures_extra.py` |
| Fig. 4 | `figures/fig4_attacker_strength`; data `tables/fig4_data_attacker_strength`, `fig4_data_by_attack` | `revision.py`, then `figures_extra.py` |
| Fig. 5 | `figures/fig5_channel_sensitivity`; data `tables/supp_lhs_summary`, `supp_lhs_sensitivity`, `supp_lhs_raw` | `review3.py lhs` |
| Fig. 6 | `figures/fig6_epsilon_sweep`; data `tables/fig6_data_per_attack`, `supp_privacy_utility` | `run_all.py` |
| Fig. 7 | `figures/fig7_adaptive`; data `tables/fig7_data_fit` | `run_all.py` |
| Fig. 8 | `figures/fig8_overhead_vs_length` | `run_all.py --reuse-latency` (or a new measurement) |
| Table 1 | `tables/table1_buffers` | `run_all.py` |
| Table 2 | KV and weight memory per model (computed from each model's configuration; see `VERIFICATION.md`) | text |
| Table 3 | `tables/table2_hyperparameters` | `run_all.py` |
| Table 4 | `tables/table3_attacks` | `run_all.py` |
| Table 5 | `tables/leaderboard` (per-channel view of `fig3_data_trf1`) | `leaderboard.py` |
| Table 6 | `tables/table4_trf1_by_type_5seeds`, `table4_recall_by_type`, `table4_cell_cardinality`; prediction `supp_cell_prediction` | `run_all.py`, `diagnostics.py`, `review3.py cellpred` |
| Table 7 | `tables/supp_recall_matched` (detector recall lowered to the real-text values) | `recall_matched.py` |
| Table 8 | `tables/table5_ablation`, `table5_ablation_unlinked` | `run_all.py` |
| Table 9 | `tables/table6_typed_cells`, `table6_redaction`, `table6_learned_cells`, `table6_learned_type_classifier` | `revision.py`, `review3.py learned` |
| Table 10 | `tables/table7_latency`, `table7b_encryption_d4096` | `run_all.py` |
| Table 11 | `tables/table8_real_leak`, `table8_real_qa`, `supp_real_*_leak`, `supp_real_*_qa`, `supp_real_typed_*`, `supp_real_significance` | `real_llm.py`, `kaggle_7b_tasks.py`, `typed_placeholders.py`, `rescore_restoration.py`, `real_significance.py` |
| Appendix A | `tables/supp_monitor`, `supp_monitor_curve` | `run_all.py`, `revision.py` |
| Table 12 (further baselines) | `tables/supp_real_extra_baselines_leak`, `supp_real_extra_baselines_qa`, `supp_real_dpprompt_leak`, `supp_real_dpprompt_qa` | `extra_baselines.py`, `dp_prompt.py` |
| GLiNER as detector | `tables/supp_gliner_pipeline` | `gliner_pipeline.py` |
| Independent judge | `tables/supp_real_judge_phi35` | `judge_independent.py` and its notebook |
| Emulated secure world | `tee_emulator/results/` | `tee_emulator/` (OP-TEE trusted application and client) |
| Numbers in the text | `tables/supp_prior` (attacker priors), `supp_oracle_detector` (perfect detector), `supp_tab_detectors` (TAB), `supp_real_detector` (Few-NERD), `supp_real_judge*`, `supp_schedule_leak`, `supp_matched_budget`, `supp_multilingual`, `supp_nsens`, `supp_utility` | `review3.py`, `tab_detectors.py`, `detector_real.py`, `real_llm.py`, `schedule_leak.py`, `revision.py`, `run_all.py` |

Some file names keep the numbering of an earlier draft (`table4_*` is now Table 6); the table above is authoritative.

`outputs/real_llm/`: raw real-model results, one line per prompt (`*_p*_w600.jsonl`), the raw notebook outputs (`kaggle_*_results.json.gz`), their summaries, and the detector predictions on TAB (`tab_pred_*.json`). Raw model answers are never edited; scores derived from them can be recomputed with the scripts above.

`outputs/logs/`: run log, raw latency samples, run summary (parameters, monitor and detector statistics).

## Read this before using the numbers

Every result in the paper comes from this package. Device hardware, OP-TEE, a real LLM, and real attack code cannot run in a plain Python environment, so the package, like the paper, separates what it measures from what it models:

1. **Measured for real:** detector recall/precision, fragmentation, the DP mechanism and the attacker's exact Bayesian inversion of it, utility collateral on proxy tasks, AES-GCM and attestation cost, KV-page encryption cost, constant-time padding cost, and end-to-end latency of a proxy decoder on the host CPU.
2. **Modelled (simulation):** what each adversary can observe. Echo rate, inversion success, KV readability under each TEE setting, embedding-probe noise, timing noise, and the monitor's output distributions are parameters in `promptleak/config.py::SimParams`. They were fixed before any experiment and **not tuned to match the paper**.
3. **Proxies:** utility tasks stand in for MMLU / GSM8K / XSum; the clinical-dense subset stands in for i2b2 (which needs a data-use agreement); latency is host CPU with a NumPy decoder, not a device.

TRF1 here is computed over gold sensitive tokens, with the attacker emitting one guess per secret slot. The attacker knows slot positions and types, the mask, schedule and cells, and a prior over values from an independently seeded corpus.

## Running on real hardware

- **Real model and benchmarks:** `pip install -e .[hf]`, then `python experiments/hf_utility.py --model <hf-id> --n 200`. Cells are built from the model's own input embeddings (`promptleak.hf.hf_embed_fn`).
- **Device latency:** run `run_all.py` on the Jetson or Pi; Table 10 and Fig. 8 are rebuilt from that device's measurements. Replace `ProxyLM` with `HFRunner` in `latency.py` to time the real model.
- **TEE:** `secure.TrustedApp` / `Enclave` define the interface an OP-TEE trusted application must implement (quote, key agreement, decrypt-into-secure-heap, authenticated page eviction). The TA itself is not included.

## Reproducibility

Exact numbers are guaranteed only in the pinned environment:

```bash
pip install -r requirements-lock.txt      # exact versions used for the shipped outputs
# or
docker build -t promptleak . && docker run --rm -v "$PWD/outputs:/promptleak/outputs" promptleak
```

With other library versions, TRF1 and utility values may differ slightly (NumPy random streams and scikit-learn
algorithms can change between releases); conclusions should not. Latency values always depend on the machine.
Two full runs in the reference environment produced identical privacy and utility tables.

The k-means step that builds the cells is sensitive to the floating-point kernel OpenBLAS selects for the CPU. On x86-64 the experiment scripts therefore set `OPENBLAS_CORETYPE=Haswell` unless the variable is already set, which gives identical digits on any AVX2-capable CPU. With another kernel (or another BLAS, or on Arm) a few table entries change in the last digit, for example 37.4 instead of 37.3; no conclusion changes.

Seeds: corpus 2026, attacker-prior corpus 31337, detector training corpus 99, experiment seeds {42, 137, 271, 314, 1729}. The vocabulary/detector cache is `data/env.pkl`; delete it to rebuild.

## Notes for the repository

The generated corpus is stored compressed as `data/promptbench_leak.jsonl.gz` (2.4 MB); unpack it with `gunzip -k data/promptbench_leak.jsonl.gz` to get `data/promptbench_leak.jsonl` (about 88 MB). Every run of `run_all.py` also rewrites it from seed 2026, so the two are identical. `data/env.pkl` is a cache and is ignored by `.gitignore`.
