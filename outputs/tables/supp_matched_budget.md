**InferDPT-style at per-token budgets equal to Our pipeline's median (0.214) and clinical-dense median (0.044) per-token budget, and at 1.5. TRF1 (%), mean ± 95% CI.**

| Configuration | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean | Proxy utility (%) |
|---|---|---|---|---|---|---|---|---|
| InferDPT-style, eps_token=0.044 | 1.8 ± 0.3 | 35.0 ± 1.3 | 37.3 ± 1.0 | 38.3 ± 1.0 | 1.9 ± 0.2 | 38.3 ± 0.9 | 25.4 ± 0.7 | 1.9 |
| InferDPT-style, eps_token=0.214 | 1.9 ± 0.2 | 35.0 ± 1.3 | 37.3 ± 1.0 | 38.3 ± 1.0 | 1.9 ± 0.2 | 38.3 ± 0.9 | 25.5 ± 0.7 | 2.0 |
| InferDPT-style, eps_token=1.5 | 2.7 ± 0.3 | 35.1 ± 1.3 | 37.3 ± 1.0 | 38.5 ± 1.0 | 2.2 ± 0.2 | 40.7 ± 0.9 | 26.1 ± 0.7 | 2.5 |
| Our pipeline (native TEE model), eps=1.5 per prompt (median eps_token 0.214) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 | 67.1 |
