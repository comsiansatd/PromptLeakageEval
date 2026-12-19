**Replacing detected tokens by a fixed placeholder instead of a DP surrogate. TRF1 (%), mean ± 95% CI. Redaction proxy utility by task: {'lookup': 0.0, 'arith': 100.0, 'summary': 100.0, 'mean': 66.66666666666667}; Our pipeline: {'lookup': 1.1666666666666667, 'arith': 100.0, 'summary': 100.0, 'mean': 67.05555555555556}.**

| Configuration | A-Sfx | A-Inv | A-KV | A-Act | A-Tim | A-Adapt | Mean | Proxy utility (%) |
|---|---|---|---|---|---|---|---|---|
| Our pipeline (native TEE model) | 13.2 ± 0.8 | 43.8 ± 1.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 1.8 ± 0.2 | 48.1 ± 1.3 | 18.9 ± 0.6 | 67.1 |
| Redaction + TEE and slot | 16.1 ± 0.8 | 16.6 ± 0.9 | 3.2 ± 0.3 | 3.2 ± 0.3 | 3.2 ± 0.3 | 18.0 ± 1.0 | 10.0 ± 0.6 | 66.7 |
| Redaction only (no TEE) | 16.1 ± 0.9 | 16.6 ± 1.0 | 17.5 ± 1.0 | 18.0 ± 1.0 | 8.3 ± 0.8 | 18.0 ± 1.0 | 15.7 ± 0.9 | 66.7 |
