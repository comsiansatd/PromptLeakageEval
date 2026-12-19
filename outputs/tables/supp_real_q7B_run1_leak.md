**Real model Qwen2.5-7B-Instruct (fp16, 2x T4), 100 English test prompts (1005 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 80.8 ± 5.6 | 80.8 ± 5.6 | 81.4 ± 5.7 |
| Our pipeline substitution | 100.0 ± 0.0 | 45.1 ± 4.8 | 54.6 ± 9.4 | 10.2 ± 1.6 | 22.6 ± 4.1 |
| InferDPT-style | 100.0 ± 0.0 | 37.6 ± 4.2 | 11.3 ± 3.2 | 0.6 ± 0.6 | 6.9 ± 1.7 |
| Redaction | 100.0 ± 0.0 | 14.4 ± 3.1 | 7.1 ± 2.4 | 7.5 ± 2.6 | 9.4 ± 2.4 |
