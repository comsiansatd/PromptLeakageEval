**Real model, 100 English test prompts (1005 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 38.5 ± 7.6 | 38.5 ± 7.6 | 40.1 ± 7.7 |
| Our pipeline substitution | 100.0 ± 0.0 | 45.1 ± 4.8 | 28.6 ± 7.4 | 6.3 ± 3.0 | 12.6 ± 3.4 |
| InferDPT-style | 100.0 ± 0.0 | 37.6 ± 4.2 | 8.0 ± 2.7 | 1.2 ± 1.1 | 5.6 ± 1.9 |
| Redaction | 100.0 ± 0.0 | 14.4 ± 3.1 | 3.3 ± 2.1 | 3.6 ± 2.2 | 5.6 ± 2.1 |
