**Real model Mistral-7B-Instruct-v0.3 (fp16, 2x T4), 500 English test prompts (5373 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 80.7 ± 2.2 | 80.7 ± 2.2 | 81.6 ± 2.1 |
| Our pipeline substitution | 100.0 ± 0.0 | 46.6 ± 1.5 | 52.9 ± 3.5 | 9.1 ± 1.0 | 24.6 ± 1.7 |
| InferDPT-style | 100.0 ± 0.0 | 38.7 ± 1.3 | 13.0 ± 1.9 | 0.4 ± 0.2 | 7.6 ± 1.0 |
| Redaction | 100.0 ± 0.0 | 15.2 ± 1.1 | 5.3 ± 0.7 | 6.2 ± 0.7 | 8.3 ± 0.8 |
