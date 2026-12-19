# Results of the reference run

Full run (simulation): 5 seeds × 600 English test prompts per seed, ε = 1.5, 19 minutes on a 2-core host CPU. All tables are in `outputs/tables`, all figures in `outputs/figures`. Privacy and utility numbers are deterministic given the seeds. Latency numbers vary between runs on a shared host (see point 8).

These results come from the software reproduction described in `README.md`. The adversary observation channels are simulated, utility uses proxy tasks, and latency is measured on a host CPU. They test how the mechanisms behave under explicit assumptions, and they are the results reported in the paper. They are not measurements on edge devices.

## Headline (Fig. 3, six-attack mean TRF1)

| Defence | Mean TRF1 (%) |
|---|---|
| Unprotected | 84.0 ± 0.3 |
| TEE-only | 55.4 ± 0.4 |
| Output-noise | 50.6 ± 0.5 |
| Penetralium-style | 51.2 ± 0.5 |
| PrivacyAsst-style | 34.1 ± 0.9 |
| InferDPT-style | 26.1 ± 0.7 |
| **Our pipeline (native TEE model)** | **18.9 ± 0.6** |
| Our pipeline (emulated, no isolation) | 33.6 ± 0.9 |

Our pipeline with modelled TEE isolation has the lowest mean leakage of all configurations. Without isolation it loses most of its advantage, because the KV cache and activations become readable.

## Main findings (reported in the paper)

1. **The advantage comes from the memory and timing channels, not the output channel.** Against A-Sfx, A-Inv and A-Adapt, our pipeline leaks *more* than InferDPT-style, by 10.5, 8.7 and 7.4 TRF1 points (paired bootstrap with 10,000 resamples and Holm correction; `tables/fig3_data_effects`). It wins clearly on A-KV and A-Act (34.1 and 35.3 points, Holm-adjusted p < 0.001). That happens because InferDPT perturbs every token, while our pipeline perturbs only detected tokens.
2. **ε has almost no effect** (Fig. 6a: mean TRF1 goes from 19.2 to 19.4 as ε rises from 0.3 to 8). Leakage is dominated by two things the budget does not touch:
   - *Detector misses.* English recall is 87.5%, and a missed token passes through in plaintext.
   - *The cell itself reveals low-cardinality values.* Definition 1 protects only *within* a cell. An attacker who sees the surrogate learns its cell, and if that cell holds a single plausible medication, town, street name or date part, the value is recovered. `table4_trf1_by_type`: A-Inv recovers 91% of MED, 87% of TOWN, 84% of CONDITION, 76% of SORT-code and 75% of DOB tokens. High-entropy fields (NHS, card, account, phone) stay at or below 5%.
   - Suggested fix: build cells type-aware, so that each cell holds many plausible values of each identifier type, and state the cell-disclosure caveat next to the DP guarantee (as the paper does).
3. **Fragmentation does not help here.** Removing it *lowers* TRF1 by 1.4 points when the attacker can link mentions of the same entity: independent redraws give it several samples. When the attacker cannot link mentions, the effect is neutral (`table5_ablation_unlinked`). The intended benefit is not observed under either assumption.
4. **The sensitivity-weighted schedule (Eq. 4) makes no measurable difference** compared with a uniform split (Δ = 0.0 TRF1, same utility).
5. **Adaptive querying (Fig. 7):** our pipeline's A-Adapt TRF1 rises from 40.1% at T = 1 to 52.3% at T = 5000. The power law a + c·T^b fits poorly (R² = 0.62). Output-noise rises from 35.7% to 98.4% (R² = 0.99). Per-prompt DP composes across resubmissions, as the paper's limitations section anticipates.
6. **The KL monitor cannot be validated here.** On the synthetic output-distribution model, detection is 11.8% at 2% false positives. The monitor's real effectiveness needs real model outputs.
7. **Utility (proxy tasks):** arithmetic and summary overlap are unaffected. Fact-lookup collapses (1.3%), because made-up capitalised answers are flagged as names and replaced. Mean retention is 67.1%.
8. **Latency (Table 10, Fig. 8):** detection, fragmentation, DP, encryption and the monitor each cost below 0.3% of the baseline. **Constant-time padding dominates, and it depends on the host's timing jitter.** The p99 slot was 21.7 ms in this run (padding 14.4%, total 14.8%) and 40.3 ms in an earlier run on the same machine (total 50.7%). Padding also rises beyond 512 tokens, because the slot was calibrated on 128-token prompts and longer contexts overrun it. The slot should be calibrated per context-length bucket. Software AES makes KV eviction about 66× more expensive than AES-NI.
9. **Multilingual (`supp_multilingual`):** the English-trained detector loses recall on Chinese (64%) and Arabic (72%). It also over-flags German and Arabic text (precision 13% and 7%).

## Robustness and design alternatives (`experiments/revision.py`)

- **Attacker strength.** With every simulated channel made weaker or stronger, the six-attack mean of our pipeline (native TEE model) is 17.4% / 18.9% / 19.6% and stays the lowest; the ordering of the nine configurations has a Spearman correlation of 0.97 (weaker) and 1.00 (stronger) with the default ordering. On A-Inv our pipeline leaks more than InferDPT-style at every level.
- **Redaction.** Replacing detected tokens by a fixed placeholder gives 10.0% mean TRF1 with the TEE and slot and 15.7% without, against 18.9% for DP substitution over shape cells, at the same proxy utility. A placeholder discloses neither the value nor its cell.
- **Type-aware cells.** With cells built per identifier type (idealised typed lexicon: the generator's labels), mean TRF1 falls from 18.9% to 10.5%; A-Inv from 43.8% to 19.3%. Types limited by detector recall (MED, CONDITION, POSTCODE) improve little.
- **Matched per-token budget.** InferDPT-style at 0.214 per token gives 25.5% mean TRF1 and 2.0% proxy utility (26.1% and 2.5% at 1.5).
- **Monitor.** Detection is 9.7% at 0.5% false positives and 22.9% at 18.9%; under drift it falls below the false-positive rate at loose thresholds.
- **Detector.** On all 2,461 English test prompts: precision 99.1%, recall 87.1%, F1 92.7%. Single-character typos in alphabetic identifiers move recall on those tokens from 86.0% to 85.0%.

## Not reproduced here

- Device latency on Snapdragon, Jetson and Raspberry Pi; OP-TEE trusted application; real KV/activation attacks.
- MMLU / GSM8K / XSum with LLaMA-3-8B (script provided: `experiments/hf_utility.py`, untested in this environment).
- i2b2 2014 (data-use agreement); a clinical-dense synthetic subset is used instead.
- Fig. 2 (architecture diagram, not data-driven).

## Validation on real models (`experiments/real_llm.py`, `experiments/detector_real.py`; Section 5.10, Table 8)

Qwen2.5-0.5B-Instruct, fp32, greedy, on a 2-core host CPU. Leakage: 100 English test prompts (at most 600 words; 1,005 sensitive tokens). Utility: 200 further prompts. Intervals are 95% bootstrap half-widths over prompts. Isolation is not available on this host.

- **KV cache:** reading the layer-0 value cache recovers 100% of prompt tokens. After inverting the mechanism: Our pipeline substitution 45.1%, InferDPT-style 37.6%, redaction 14.4% (simulated A-KV without isolation: 46.8%, 37.3%, 17.5%).
- **Output channel:** the real model repeats 38.5% of sensitive tokens unprotected (the simulation assumes 80%). Our pipeline: 6.3% at face value, 12.6% with inversion; InferDPT-style 1.2% / 5.6%; redaction 3.6% / 5.6%. Ordering as in Fig. 3, absolute values lower than simulated.
- **Entity QA:** unprotected 94.5%; substitution 15.5%, **79.5% after restoring the originals on the client**; InferDPT-style 3.0% / 11.0%; redaction with numbered placeholders 7.5% / 34.5% (restoration tolerant of the brackets and case the model drops; 25.0% with exact matching only); typed placeholders such as [NAME_1] 5.5% / 74.0%.
- **Latency:** 100.7 ms per token, slot 125.6 ms, total overhead 17.2% (padding dominates), 4.2% slot overruns, about 3.2 GiB resident.
- **Detector on real text (Few-NERD, 3,000 sentences):** recall 60.3% on persons and 61.1% on locations (87.5% on the synthetic split).

### Robustness of the real-model results

- **Second model (Qwen2.5-1.5B, bfloat16; 50 leakage / 100 QA prompts):** KV after inversion 49.1% (our pipeline), 42.1% (InferDPT-style), 16.5% (redaction). The larger model repeats more (echo 62.3%); our pipeline output 9.0% / 17.8%. QA restored: Our pipeline 79.0%, redaction 36.0%.
- **Second run of the 0.5B model (new prompts and seeds):** KV 41.4 / 33.7 / 13.2%; QA restored 81.0% vs 31.0% for redaction. A rerun of the first QA run reproduced all 200 results exactly.
- **Deeper layers (ridge probes trained on 29,501 attacker tokens):** activations entering layers 6-23 reveal 96-98% of all tokens and 54-75% of sensitive tokens unprotected (22-30% with our pipeline); mid-layer values reveal 74-83% of tokens but 1-4% of sensitive tokens (layer 23: 34%).
- **First 7B run, Qwen2.5-7B-Instruct (superseded by the 500-prompt round below; fp16 on 2x T4 via experiments/kaggle_7b.ipynb; same 100 / 200 prompts as the first 0.5B run):** KV after inversion 45.1 / 37.6 / 14.4% (identical to 0.5B, since the cache exposes the sanitised prompt exactly). Echo 80.8% unprotected (the simulation assumes 80%); our pipeline output 10.2% / 22.6%. QA: unprotected 98.5%; our pipeline restored 92.0% vs redaction restored 43.5% (judge: 74.5% vs 25.5%).
- **First 7B run, Mistral-7B-Instruct-v0.3 (superseded by the 500-prompt round below; fp16 on 2x T4 via experiments/kaggle_mistral7b.ipynb; same 100 / 200 prompts):** the layer-0 value cache again yields every prompt token, so KV after inversion is again 45.1 / 37.6 / 14.4%. Echo 78.5% unprotected; our pipeline output 9.1% / 21.8% (InferDPT-style 1.1% / 6.8%, redaction 7.3% / 9.1%). QA: unprotected 95.5%; our pipeline 12.5% as answered, 85.0% restored; redaction restored 38.5%; InferDPT-style restored 15.5%. Judge: 70.5% vs 30.5%; token F1: 69.1% vs 25.9%.
- **Answer scoring:** a blind judge (Qwen2.5-1.5B) and token F1 keep the ranking: 0.5B restored our pipeline 69.0% (judge) / 73.9% (F1) vs opaque redaction 29.0% / 32.4% after tolerant restoration (1.5B 69.0 vs 36.0; Qwen2.5-7B 74.5 / 83.6 vs 37.0 / 47.9; Mistral-7B 70.5 / 69.1 vs 34.0 / 29.8).

## Third review (`experiments/review3.py`, `typed_placeholders.py`, `tab_detectors.py`, `real_significance.py`, `leaderboard.py`)

- **Per channel** (`tables/leaderboard`; output / memory / timing / six-attack mean): Our pipeline 35.0 / 3.2 / 1.8 / 18.9; InferDPT-style 26.2 / 37.9 / 2.2 / 26.1; Output-noise 26.0 / 98.4 / 29.2 / 50.6. The memory-channel advantage is the isolation model, not the sanitiser.
- **Statistics:** 10,000 paired bootstrap resamples with Holm correction (`fig3_data_effects`, `supp_real_significance`). Against PrivacyAsst-style on the output attacks: +0.3, −0.2, 0.0 (Holm p ≥ 0.25), so there is no difference there.
- **Attacker prior not taken from the generator** (`supp_prior`): Our pipeline / InferDPT-style / redaction 18.9 / 26.1 / 10.0 with the generator prior, 17.8 / 25.3 / 8.4 with a flat prior, 16.8 / 21.7 / 10.0 with a prior from a 5% sample.
- **Per-type leakage predicted** from detector recall, cell size and the mechanism (`supp_cell_prediction`): Pearson r = 0.976, mean absolute error 8.7 points.
- **Learned type-aware cells** (`table6_learned_cells`): 10.4 ± 0.5 mean TRF1 with a contextual type classifier, close to the 10.5 of label-typed cells (the templates make the type evident, so the classifier is near perfect; real text would be harder).
- **Real text, TAB (ECHR test split):** recall of our detector 58.0% [56.3, 59.8] (persons 43.1%); Presidio 80.2% [78.1, 82.3]; GLiNER 80.3% [77.7, 82.6] (persons 95.9%). Precision 53.5–54.2% for all three (`supp_tab_detectors`).
- **Typed placeholders, Qwen2.5-0.5B** (`supp_real_typed_q0.5B`): QA 74.0% after restoration, against 79.5% for substitution (difference 5.5 [−1.5, 12.5], p = 0.14) and 34.5% for opaque placeholders (+39.5 [32.0, 47.0]).
- **Channel sensitivity, 1,000 Latin-hypercube draws** of the six simulated channel parameters: see `supp_lhs_summary`, `supp_lhs_sensitivity` and Fig. 5.

## Detector recall lowered to the real-text values (`supp_recall_matched`, Table 7)

The package detector's true positives were removed at random until recall on the evaluated prompts was 79.7% and 58.0% (the latter is its recall on TAB); false positives kept. Six-attack mean TRF1: our pipeline (native TEE model) 18.9 / 22.1 / 30.5; emulated, no isolation 33.6 / 39.2 / 52.5; redaction with TEE and slot 10.0 / 15.3 / 27.1; InferDPT-style, which uses no detector, 26.1. At 58% recall our pipeline leaks more than InferDPT-style (A-Sfx 40.3, A-Inv 63.6). Memory-channel figures do not change, because isolation is assumed.

Low-cardinality types (medication, condition, town; 13% of sensitive tokens): token-weighted A-Inv 86.2% on them, 37.5% on the other 13 types, 43.9% overall.

## 7B models, second round (500 prompts each; `supp_real_q7B_n500_*`, `supp_real_mistral7B_n500_*`)

| | Qwen2.5-7B | Mistral-7B |
|---|---|---|
| KV TRF1, no isolation: substitution / InferDPT-style / redaction | 46.6 / 38.7 / 15.2 | 46.6 / 38.7 / 15.2 |
| Output after inversion: unprotected / substitution / InferDPT-style / redaction | 82.9 / 22.4 / 7.1 / 8.5 | 81.6 / 24.6 / 7.6 / 8.3 |
| Entity QA restored: substitution / typed redaction / opaque redaction / InferDPT-style | 92.8 / 91.2 / 54.6 / 23.2 | 85.8 / 88.6 / 45.6 / 15.6 |
| Summaries, gold values kept: unprotected / substitution / typed redaction | 90.0 / 83.8 / 97.5 | 92.3 / 90.4 / 96.8 |

Substitution minus typed redaction (QA restored): +1.6 [-1.6, +4.8], p = 0.35 (Qwen); -2.8 [-6.6, +1.0], p = 0.17 (Mistral).

Independent judge (Phi-3.5-mini-instruct, `supp_real_judge_phi35`): agreement with exact containment 94.1%; QA restored substitution / typed redaction / opaque redaction 89.6 / 90.6 / 50.6 (Qwen2.5-7B) and 80.0 / 84.8 / 36.4 (Mistral-7B).

## Further baselines on Qwen2.5-0.5B (`supp_real_extra_baselines_*`, `supp_real_dpprompt_*`)

KV TRF1 / echo / output after inversion / QA restored, on the first 50 leakage and 109 QA prompts of Table 10: Our pipeline 45.2 / 31.7 / 14.2 / 78.9; InferDPT-style 38.8 / 6.2 / 3.5 / 9.2; redaction 11.7 / 2.5 / 3.5 / 36.7; SanText+ (eps 1.5) 58.8 / 18.1 / 12.9 / 45.0; SanText+ (eps 15) 70.4 / 15.6 / 12.3 / 51.4; CusText+ 47.5 / 5.8 / 3.1 / 10.1. DP-Prompt (flan-t5-base, T = 0.75, 40 and 80 prompts): KV 60.7, output 16.3, QA 56.2 with no restoration.

## GLiNER as the detector (`supp_gliner_pipeline`)

Recall 96.1% (precision 50.2%) against 87.1% (99.1%) for the package detector on the same prompts. Our pipeline mean TRF1 18.9 -> 15.0 (A-Sfx 13.2 -> 4.6, A-Inv 43.8 -> 37.1); redaction 10.0 -> 5.4.

## Emulated OP-TEE secure world (`tee_emulator/`)

AES-GCM-encrypted KV caches decrypted and used for attention inside an OP-TEE 4.4.0 trusted application on QEMU; outputs match the plaintext computation within 2.2e-7. 15 MiB secure DRAM by default, 11.9 MiB allocatable by the TA; caches up to 3.5 MiB load, 4 MiB fails. Each secure call adds 5 to 10 ms in emulation (relative only).

## What the budget schedule reveals (`experiments/schedule_leak.py`, table `supp_schedule_leak`)

- **From the surrogates alone, almost nothing:** over 22,323 flagged English test tokens, the total variation distance between the mechanism's output at the scheduled budget and at the uniform budget eps/n_sens has median 0.0003 and maximum 0.0054.
- **From the budgets themselves, a lot:** an attacker told eps_t (as ours is) predicts the identifier type with 37.6% accuracy from the relative budget alone, against 15.8% for the most frequent type (1.36 of 3.61 bits). Reconstruction is unchanged under a uniform schedule, so the uniform schedule removes this at no cost.

## Diagnostics (`experiments/diagnostics.py`)

- **Detector recall by type** (all 2,461 English test prompts): CONDITION 35.9%, MED 37.0%, POSTCODE 42.5%, EMAIL 83.1%; every other type is at 96% or above. These are the types with the highest A-Sfx leakage.
- **Cell cardinality:** the median number of same-type values sharing a cell is 1 for MED, TOWN, SORT and DOB, 1.5 for CONDITION and 2 for STREET, against 12 to 48 for names, card numbers, e-mail addresses, postcodes and phone numbers. Note that the synthetic corpus has only 12 medications, 12 conditions and 16 towns.
- **Mechanism flatness:** the probability ratio inside a cell is bounded by exp(eps_t/2). At the median per-token budget (0.214) the median ratio is 1.10, so substitution is close to uniform sampling within the cell, which is why eps has almost no effect and why our pipeline matches PrivacyAsst-style (uniform within cell) on the output-side attacks.
