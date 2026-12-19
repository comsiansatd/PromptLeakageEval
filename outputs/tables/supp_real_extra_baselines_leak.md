**Qwen2.5-0.5B-Instruct, same 50 prompts and seeds as Table 10; SanText+ and CusText+ as in the authors' code, attacker knows the mechanism and budget.**

| Input defence | KV tokens recovered (%) | KV TRF1 (%) | Echo rate (%) | Output, face value (%) | Output, with inversion (%) |
|---|---|---|---|---|---|
| SanText+ (eps 1.5) | 100.0 ± 0.0 | 58.8 ± 5.6 | 18.1 ± 7.7 | 12.5 ± 5.9 | 12.9 ± 5.7 |
| SanText+ (eps 15) | 100.0 ± 0.0 | 70.4 ± 4.4 | 15.6 ± 8.8 | 11.9 ± 7.8 | 12.3 ± 7.2 |
| CusText+ | 100.0 ± 0.0 | 47.5 ± 5.3 | 5.8 ± 5.1 | 0.6 ± 0.7 | 3.1 ± 2.5 |
