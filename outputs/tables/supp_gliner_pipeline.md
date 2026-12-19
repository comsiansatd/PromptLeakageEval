**TRF1 (%) with the package detector and with GLiNER PII as the detector (recall 96.1%, precision 50.2% on these 1834 prompts); mean ± 95% CI (t) over 5 seeds, 600 prompts per seed.**

| Detector | Defence | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean |
|---|---|---|---|---|---|---|---|---|
| Package detector (default) | Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 |
| Package detector (default) | Redaction + TEE and slot | 16.1 ± 0.8 | 16.6 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 18.0 ± 1.0 | 10.0 ± 0.6 |
| GLiNER PII (zero-shot) | Our pipeline (native TEE model) | 4.6 ± 1.3 | 37.1 ± 1.5 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.7 ± 0.4 | 40.5 ± 1.6 | 15.0 ± 0.8 |
| GLiNER PII (zero-shot) | Redaction + TEE and slot | 7.2 ± 1.7 | 7.5 ± 1.7 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 7.9 ± 1.9 | 5.4 ± 1.0 |
