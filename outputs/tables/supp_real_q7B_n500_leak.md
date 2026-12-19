**Real model Qwen2.5-7B-Instruct (fp16, 2x T4), 500 English test prompts (5373 sensitive tokens), eps=1.5; share of sensitive tokens ± 95% half-width of a bootstrap over prompts. KV: layer-0 value cache read without isolation.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| Unprotected | 100.0 ± 0.0 | 100.0 ± 0.0 | 82.2 ± 1.7 | 82.2 ± 1.7 | 82.9 ± 1.7 |
| Our pipeline substitution | 100.0 ± 0.0 | 46.6 ± 1.5 | 50.1 ± 3.6 | 10.9 ± 1.1 | 22.4 ± 1.7 |
| InferDPT-style | 100.0 ± 0.0 | 38.7 ± 1.3 | 11.0 ± 1.9 | 0.9 ± 0.5 | 7.1 ± 0.9 |
| Redaction | 100.0 ± 0.0 | 15.2 ± 1.1 | 5.4 ± 0.8 | 6.1 ± 0.9 | 8.5 ± 0.9 |
