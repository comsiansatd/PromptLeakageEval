**Real model, 50 English test prompts (454 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 62.3 ± 10.4 | 62.3 ± 10.4 | 64.5 ± 9.5 |
| Our pipeline substitution | 100.0 ± 0.0 | 49.1 ± 6.1 | 36.8 ± 9.9 | 9.0 ± 3.4 | 17.8 ± 5.4 |
| InferDPT-style | 100.0 ± 0.0 | 42.1 ± 5.7 | 2.0 ± 1.8 | 0.0 ± 0.0 | 4.4 ± 1.6 |
| Redaction | 100.0 ± 0.0 | 16.5 ± 3.3 | 5.5 ± 2.1 | 5.9 ± 2.3 | 9.3 ± 2.4 |
