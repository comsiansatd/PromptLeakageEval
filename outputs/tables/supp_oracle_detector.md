**TRF1 (%) with the trained detector and with a perfect detector that flags exactly the gold sensitive tokens; mean ± 95% CI (t) over 5 seeds, 600 prompts per seed. With a perfect detector the remaining output-side leakage of substitution is cell disclosure alone.**

| Detector | Defence | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean |
|---|---|---|---|---|---|---|---|---|
| Trained detector (default) | Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 |
| Trained detector (default) | PrivacyAsst-style | 12.9 ± 0.8 | 44.0 ± 1.4 | 46.7 ± 1.1 | 48.1 ± 1.1 | 4.9 ± 0.4 | 48.1 ± 1.1 | 34.1 ± 0.9 |
| Trained detector (default) | Redaction + TEE and slot | 16.1 ± 0.8 | 16.6 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 18.0 ± 1.0 | 10.0 ± 0.6 |
| Perfect detector (gold labels) | Our pipeline (native TEE model) | 1.5 ± 0.1 | 35.2 ± 0.8 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.7 ± 0.3 | 38.3 ± 1.0 | 13.9 ± 0.4 |
| Perfect detector (gold labels) | PrivacyAsst-style | 1.9 ± 0.3 | 35.2 ± 0.9 | 37.3 ± 0.7 | 38.3 ± 0.8 | 1.7 ± 0.3 | 38.3 ± 0.8 | 25.4 ± 0.6 |
| Perfect detector (gold labels) | Redaction + TEE and slot | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 |
