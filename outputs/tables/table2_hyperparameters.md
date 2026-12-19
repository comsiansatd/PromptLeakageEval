**Hyperparameters (from the paper's Table 2) used in every run.**

| Parameter | Value |
|---|---|
| Per-prompt DP budget ε | 1.5 |
| Candidate-cell size K_c | 64 |
| Schedule temperature T_sch | 0.7 |
| Sensitivity threshold τ_σ | 0.35 |
| Sensitivity weight α | 0.7 |
| Sensitivity weight β | 0.3 |
| Fragment target length L_frag | 24 |
| Co-sensitivity penalty λ_co | 0.5 |
| KL threshold (init.) τ0 | 0.12 |
| KL EMA rate λ_KL | 0.05 |
| Monitor window W | 16 |
| Constant-time slot (percentile of decode latency) | 99.0 |
