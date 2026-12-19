# Clean-room reproduction check

Date: 13 December 2026. The package zip was unpacked into an empty folder, a fresh virtual environment was
created from `requirements-lock.txt` (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1,
matplotlib 3.11.2, cryptography 50.0.1), and `python experiments/run_all.py` was run with no cache
(vocabulary, detector and dataset rebuilt from seeds). Runtime 20.5 minutes on 2 CPU cores.

Every generated CSV table was compared byte for byte with the shipped copy:

| Result | Tables |
|---|---|
| Identical | all tables except the three below, including fig3_data_trf1, fig3_data_bootstrap, table4_*, table5_ablation_unlinked, table6_*, fig4_data_*, fig5_data_composite, fig6_data_privacy_utility, fig7_data_fit and every supp_* table |
| Differ (timing only) | table7_latency, table7b_encryption_d4096, and the latency column of table5_ablation (all TRF1 and utility values in table5_ablation identical) |

Latency is a wall-clock measurement and varies with the machine and its load; at 128 tokens the total
overhead was 14.8% in the shipped run and 31.6% in the clean-room run on the same shared host.

## Revision of 16 December 2026

- The paired bootstrap behind Section 5.1 now resamples prompts and recomputes TRF1 itself, so its point estimates equal the differences in Fig. 3 exactly. Earlier versions bootstrapped a per-prompt recovery rate, which gave smaller gaps (for example 8.3 instead of 10.5 points on A-Sfx). `fig3_data_bootstrap` was regenerated; `fig3_data_trf1` was re-run with the same seeds and prompts and is identical.
- New script `experiments/schedule_leak.py` writes `supp_schedule_leak` (what the sensitivity-weighted budget schedule reveals).

## Real-model validation (17 December 2026)

`experiments/real_llm.py` and `experiments/detector_real.py` were run once on a 2-core x86-64 host CPU with Qwen2.5-0.5B-Instruct (Hugging Face weights, fp32, greedy decoding). Greedy decoding on CPU is deterministic for a given torch build, but token choices can differ across torch versions or CPUs, so rerunning may change individual answers slightly; the leakage stage resumes from its per-prompt file if stopped.

## Robustness runs (17 December 2026)

The first QA run was repeated and reproduced all 200 per-prompt results exactly. The 1.5B model ran in bfloat16 because float32 needs about 6.5 GB on this host. For the 1.5B answers the judge model is the model that answered, so that scoring is less independent. One raw model answer in `outputs/real_llm/qa_q1.5B_run1_p100_w600.jsonl` is an invented e-mail address; raw answers are kept as generated.

## 7B model (17 December 2026)

Qwen2.5-7B-Instruct ran in a Kaggle notebook (`experiments/kaggle_7b.ipynb`, fp16, 2x T4, torch 2.11.0, transformers 5.20.2; 1 h 10 min). Before that, the same notebook code was run here on Qwen2.5-0.5B for three prompts and, scored with `experiments/kaggle_7b_tasks.py`, reproduced the existing 0.5B per-prompt results and answers exactly. The raw notebook output is `outputs/real_llm/kaggle_7b_results.json.gz`.

## Mistral-7B, second model family (17 December 2026)

Mistral-7B-Instruct-v0.3 ran in a Kaggle notebook (`experiments/kaggle_mistral7b.ipynb`, fp16, 2x T4, torch 2.11.0+cu130, transformers 5.20.2) on the same task file as the Qwen2.5-7B run. The notebook passes `add_special_tokens=False` to the tokenizer, because the chat template already adds the start token; `experiments/kaggle_7b.ipynb` now carries the same change. The published Qwen2.5-7B run used the earlier version; with the change, the Qwen notebook code gives identical value-cache results on 80 of 80 checked prompts, so those results stand. The raw notebook output is `outputs/real_llm/kaggle_mistral7b_results.json.gz`: 400 leakage records and 800 answers, none empty. It was scored with `experiments/kaggle_7b_tasks.py score` and summarised with the new `aggregate` step; run on the Qwen2.5-7B output, `aggregate` reproduces the published `supp_real_q7B_run1_*` tables byte for byte. The judge (Qwen2.5-1.5B-Instruct, bfloat16, host CPU) scored all 200 Mistral answers in 16.6 min.

## Third review: re-scoring and new runs

- **Tolerant placeholder restoration.** `experiments/rescore_restoration.py` recomputed only the derived "Redaction + restore" entries (the restored answer and its score) in the five QA progress files. The model's own answers, including the raw "Redaction" answer from which restoration starts, are unchanged; this was checked field by field against the previous files. Restored redaction accuracy: 0.5B 34.5% (was 25.0% with exact matching), second 0.5B run 41.0%, 1.5B 44.0%, Qwen2.5-7B 56.0%, Mistral-7B 44.5%. The judge was re-run on these entries only (`judge*.json`).
- **Simulation.** All main tables reproduce exactly after the rename of "DP-SGD-style" to "Output-noise"; only the name changes.
- **New runs.** Latin-hypercube sensitivity (1,000 draws, 32 min), attacker priors, learned type-aware cells, cell-level prediction, perfect detector, typed placeholders on Qwen2.5-0.5B and 1.5B, TAB detector comparison, significance tests. Their tables are listed in the README map.
- **Second-round GPU runs.** Qwen2.5-7B and Mistral-7B ran on Kaggle (two T4, fp16, torch 2.11, transformers 5.20) on all 500 leakage, 500 QA and 150 summary tasks; the raw files are `outputs/real_llm/kaggle_v2_*_results.json.gz` and were scored with `kaggle_7b_tasks.py score2`.
- **Further baselines, GLiNER and the emulator** were run on the build machine (two CPU cores); SanText+ and CusText+ were checked against their authors' code (github.com/xiangyue9607/SanText, github.com/sai4july/CusText). Every secure-world output in the emulator was decrypted and compared with numpy.
- **Independent judge.** Phi-3.5-mini-instruct judged all 9,000 saved 7B answers on Google Colab (one T4, fp16) with `experiments/colab_judge_phi35.ipynb`; the raw verdicts are `outputs/real_llm/judge_phi35_results.json.gz`, scored with `judge_independent.py score` into `tables/supp_real_judge_phi35`.

## Note on labels

The evaluated pipeline had a working name during the experiments. To match the paper, that name was later replaced by "Our pipeline" in every condition label of the saved outputs (tables, progress files and archived real-model results) and the code package was renamed `promptleak`. Only labels changed: no number, prompt or model output was altered, and rerunning `recall_matched.py` and `real_significance.py` after the change reproduced their tables exactly.
