**TRF1 (%) under attacker priors that do not use the generator's value frequencies; mean ± 95% CI (t) over 5 seeds, 600 English test prompts per seed.**

| Attacker prior | Defence | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean |
|---|---|---|---|---|---|---|---|---|
| Generator frequencies (default) | Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 |
| Generator frequencies (default) | InferDPT-style | 2.7 ± 0.3 | 35.1 ± 1.3 | 37.3 ± 1.0 | 38.5 ± 1.0 | 2.2 ± 0.2 | 40.7 ± 0.9 | 26.1 ± 0.7 |
| Generator frequencies (default) | PrivacyAsst-style | 12.9 ± 0.8 | 44.0 ± 1.4 | 46.7 ± 1.1 | 48.1 ± 1.1 | 4.9 ± 0.4 | 48.1 ± 1.1 | 34.1 ± 0.9 |
| Generator frequencies (default) | Redaction + TEE and slot | 16.1 ± 0.8 | 16.6 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 18.0 ± 1.0 | 10.0 ± 0.6 |
| Generator frequencies (default) | Unprotected | 87.4 ± 0.3 | 90.5 ± 0.5 | 97.0 ± 0.1 | 100.0 ± 0.0 | 29.2 ± 0.9 | 100.0 ± 0.0 | 84.0 ± 0.3 |
| Flat over the observed values (support only) | Our pipeline (native TEE model) | 13.0 ± 0.8 | 42.5 ± 1.6 | 1.4 ± 0.2 | 1.4 ± 0.2 | 1.5 ± 0.3 | 46.7 ± 1.3 | 17.8 ± 0.7 |
| Flat over the observed values (support only) | InferDPT-style | 2.5 ± 0.3 | 34.2 ± 1.2 | 36.5 ± 1.1 | 37.5 ± 1.1 | 2.1 ± 0.2 | 39.2 ± 0.9 | 25.3 ± 0.7 |
| Flat over the observed values (support only) | PrivacyAsst-style | 12.7 ± 0.6 | 42.6 ± 1.6 | 45.2 ± 1.5 | 46.6 ± 1.4 | 5.0 ± 0.4 | 46.6 ± 1.4 | 33.1 ± 1.0 |
| Flat over the observed values (support only) | Redaction + TEE and slot | 14.6 ± 0.9 | 15.0 ± 1.0 | 1.4 ± 0.2 | 1.4 ± 0.2 | 1.5 ± 0.3 | 16.5 ± 1.0 | 8.4 ± 0.6 |
| Flat over the observed values (support only) | Unprotected | 87.2 ± 0.4 | 90.3 ± 0.6 | 96.9 ± 0.2 | 100.0 ± 0.0 | 28.6 ± 1.3 | 100.0 ± 0.0 | 83.8 ± 0.4 |
| Frequencies from 5% of the attacker corpus | Our pipeline (native TEE model) | 13.1 ± 0.9 | 38.1 ± 1.4 | 3.1 ± 0.2 | 3.1 ± 0.2 | 1.6 ± 0.4 | 41.7 ± 1.4 | 16.8 ± 0.6 |
| Frequencies from 5% of the attacker corpus | InferDPT-style | 2.8 ± 0.2 | 29.2 ± 1.4 | 31.0 ± 1.2 | 31.8 ± 1.1 | 2.1 ± 0.2 | 33.4 ± 1.1 | 21.7 ± 0.8 |
| Frequencies from 5% of the attacker corpus | PrivacyAsst-style | 13.0 ± 0.7 | 38.5 ± 1.2 | 40.9 ± 1.2 | 42.0 ± 1.1 | 5.0 ± 0.4 | 42.0 ± 1.1 | 30.2 ± 0.9 |
| Frequencies from 5% of the attacker corpus | Redaction + TEE and slot | 16.3 ± 0.6 | 16.5 ± 0.9 | 3.1 ± 0.2 | 3.1 ± 0.2 | 3.1 ± 0.3 | 18.1 ± 1.0 | 10.0 ± 0.5 |
| Frequencies from 5% of the attacker corpus | Unprotected | 87.1 ± 0.6 | 90.2 ± 0.9 | 96.8 ± 0.4 | 100.0 ± 0.0 | 26.8 ± 1.4 | 100.0 ± 0.0 | 83.5 ± 0.5 |
