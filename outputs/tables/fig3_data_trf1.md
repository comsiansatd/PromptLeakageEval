**TRF1 (%) per attack, mean ± 95% CI over 5 seeds, 600 English prompts per seed, eps=1.5. A-Adapt uses T=16 queries. Simulated channels; not hardware measurements.**

| Defence | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean |
|---|---|---|---|---|---|---|---|
| Unprotected | 87.4 ± 0.3 | 90.5 ± 0.5 | 97.0 ± 0.1 | 100.0 ± 0.0 | 29.2 ± 0.9 | 100.0 ± 0.0 | 84.0 ± 0.3 |
| TEE-only | 86.6 ± 0.9 | 90.3 ± 0.6 | 3.2 ± 0.3 | 23.0 ± 0.5 | 29.5 ± 1.0 | 100.0 ± 0.0 | 55.4 ± 0.4 |
| Output-noise | 2.8 ± 0.2 | 35.3 ± 1.2 | 96.8 ± 0.3 | 100.0 ± 0.0 | 29.2 ± 0.7 | 39.8 ± 1.2 | 50.6 ± 0.5 |
| InferDPT-style | 2.7 ± 0.3 | 35.1 ± 1.3 | 37.3 ± 1.0 | 38.5 ± 1.0 | 2.2 ± 0.2 | 40.7 ± 0.9 | 26.1 ± 0.7 |
| PrivacyAsst-style | 12.9 ± 0.8 | 44.0 ± 1.4 | 46.7 ± 1.1 | 48.1 ± 1.1 | 4.9 ± 0.4 | 48.1 ± 1.1 | 34.1 ± 0.9 |
| Penetralium-style | 23.1 ± 1.5 | 45.1 ± 1.4 | 96.8 ± 0.5 | 22.8 ± 0.8 | 29.0 ± 1.4 | 90.3 ± 0.3 | 51.2 ± 0.5 |
| Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 |
| Our pipeline (emulated, no isolation) | 13.3 ± 0.8 | 43.6 ± 1.6 | 46.8 ± 1.1 | 48.1 ± 1.2 | 1.6 ± 0.3 | 48.1 ± 1.1 | 33.6 ± 0.9 |
| Our pipeline (emulated, throttled) | 13.3 ± 0.8 | 43.6 ± 1.6 | 46.8 ± 1.1 | 48.1 ± 1.2 | 2.0 ± 0.2 | 48.1 ± 1.1 | 33.7 ± 0.9 |
