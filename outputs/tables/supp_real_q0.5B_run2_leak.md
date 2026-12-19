**Real model, 50 English test prompts (522 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 46.4 ± 12.6 | 46.4 ± 12.6 | 47.5 ± 12.1 |
| Our pipeline substitution | 100.0 ± 0.0 | 41.4 ± 4.5 | 26.4 ± 9.1 | 5.0 ± 2.6 | 11.3 ± 4.4 |
| InferDPT-style | 100.0 ± 0.0 | 33.7 ± 3.8 | 6.7 ± 3.2 | 2.1 ± 1.9 | 4.4 ± 2.2 |
| Redaction | 100.0 ± 0.0 | 13.2 ± 3.6 | 3.4 ± 1.8 | 3.4 ± 1.8 | 5.4 ± 2.2 |
