**TRF1 (%) with the package detector's recall lowered to the values measured on real text (TAB): true positives removed at random, false positives kept; mean ± 95% CI (t) over 5 seeds, 600 English test prompts per seed.**

| Detector | Defence | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean |
|---|---|---|---|---|---|---|---|---|
| Package detector (recall 87.1%) | Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 |
| Package detector (recall 87.1%) | Our pipeline (emulated, no isolation) | 13.3 ± 0.8 | 43.6 ± 1.6 | 46.8 ± 1.1 | 48.1 ± 1.2 | 1.6 ± 0.3 | 48.1 ± 1.1 | 33.6 ± 0.9 |
| Package detector (recall 87.1%) | Redaction + TEE and slot | 16.1 ± 0.8 | 16.6 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 18.0 ± 1.0 | 10.0 ± 0.6 |
| Recall 80% (recall 79.7%, precision 99.0%) | Our pipeline (native TEE model) | 19.4 ± 0.9 | 50.0 ± 1.5 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.6 ± 0.2 | 55.1 ± 1.2 | 22.1 ± 0.6 |
| Recall 80% (recall 79.7%, precision 99.0%) | Our pipeline (emulated, no isolation) | 19.6 ± 1.1 | 49.8 ± 1.4 | 53.5 ± 1.3 | 55.1 ± 1.3 | 1.7 ± 0.3 | 55.3 ± 1.3 | 39.2 ± 1.0 |
| Recall 80% (recall 79.7%, precision 99.0%) | Redaction + TEE and slot | 25.8 ± 0.8 | 26.7 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 2.9 ± 0.4 | 29.8 ± 1.0 | 15.3 ± 0.6 |
| Recall 58% (recall 58.0%, precision 98.6%) | Our pipeline (native TEE model) | 40.3 ± 1.1 | 63.6 ± 1.8 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.9 ± 0.2 | 70.6 ± 1.2 | 30.5 ± 0.7 |
| Recall 58% (recall 58.0%, precision 98.6%) | Our pipeline (emulated, no isolation) | 40.1 ± 1.4 | 63.5 ± 1.7 | 68.4 ± 1.2 | 70.6 ± 1.2 | 1.9 ± 0.4 | 70.6 ± 1.2 | 52.5 ± 1.1 |
| Recall 58% (recall 58.0%, precision 98.6%) | Redaction + TEE and slot | 47.7 ± 1.7 | 50.2 ± 1.2 | 3.2 ± 0.3 | 3.2 ± 0.3 | 2.6 ± 0.4 | 55.6 ± 1.7 | 27.1 ± 0.8 |
| Does not use the detector | InferDPT-style | 2.7 ± 0.3 | 35.1 ± 1.3 | 37.3 ± 1.0 | 38.5 ± 1.0 | 2.2 ± 0.2 | 40.7 ± 0.9 | 26.1 ± 0.7 |
