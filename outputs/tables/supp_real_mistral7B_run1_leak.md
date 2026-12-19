**Real model Mistral-7B-Instruct-v0.3 (fp16, 2x T4), 100 English test prompts (1005 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 78.5 ± 3.8 | 78.5 ± 3.8 | 79.3 ± 3.8 |
| Our pipeline substitution | 100.0 ± 0.0 | 45.1 ± 4.8 | 52.6 ± 7.2 | 9.1 ± 1.7 | 21.8 ± 3.2 |
| InferDPT-style | 100.0 ± 0.0 | 37.6 ± 4.2 | 16.6 ± 4.3 | 1.1 ± 1.0 | 6.8 ± 1.8 |
| Redaction | 100.0 ± 0.0 | 14.4 ± 3.1 | 6.8 ± 1.8 | 7.3 ± 1.8 | 9.1 ± 1.9 |
