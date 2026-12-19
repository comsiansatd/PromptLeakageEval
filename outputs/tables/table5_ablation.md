**Leave-one-out ablation (six-attack mean TRF1; utility on proxy tasks; latency on this host).**

| Configuration | TRF1 (%) | Δ | Largest rise | Utility retention (%) | Latency n=128 (ms, host) |
|---|---|---|---|---|---|
| Full pipeline | 18.9 | - | - | 67.1 ± 0.2 | 1556 |
| - Constant-time slot | 19.4 | +0.5 | A-Tim (+3.2) | 67.1 ± 0.2 | 1361 |
| - Fragmentation | 17.5 | -1.4 | A-KV (+0.0) | 67.1 ± 0.2 | 1556 |
| - Embedding encryption | 20.3 | +1.4 | A-Act (+9.0) | 67.1 ± 0.2 | 1556 |
| - DP substitution | 47.6 | +28.8 | A-Sfx (+74.0) | 100.0 ± 0.0 | 1556 |
| - Schedule (uniform eps_t) | 18.9 | +0.0 | A-Inv (+0.0) | 67.1 ± 0.2 | 1556 |
| Unprotected | 84.0 | +65.1 | - | 100.0 ± 0.0 | 1356 |
