**Learned (ridge) inversion of deeper layers, trained on 29501 tokens of the attacker's own prompts; 100 English test prompts, no isolation; 95% bootstrap half-widths over prompts.**

| Observed state | Prompt tokens recovered (%) | TRF1 unprotected (%) | TRF1 Our pipeline (%) |
|---|---|---|---|
| value, layer 6 | 80.8 ± 2.2 | 2.9 ± 1.2 | 0.2 ± 0.3 |
| value, layer 12 | 73.8 ± 2.7 | 1.1 ± 0.6 | 0.1 ± 0.2 |
| value, layer 18 | 78.6 ± 2.1 | 3.7 ± 1.2 | 0.4 ± 0.3 |
| value, layer 23 | 82.6 ± 1.4 | 33.8 ± 3.3 | 13.6 ± 3.1 |
| activation, layer 6 | 98.0 ± 0.4 | 74.5 ± 3.5 | 29.5 ± 4.4 |
| activation, layer 12 | 97.1 ± 0.5 | 64.2 ± 3.7 | 26.5 ± 4.6 |
| activation, layer 18 | 97.1 ± 0.5 | 64.1 ± 3.2 | 27.0 ± 4.4 |
| activation, layer 23 | 96.2 ± 0.6 | 54.0 ± 3.1 | 22.5 ± 3.3 |
