**Entity QA answers of qa (first run) scored three ways; judge = Qwen/Qwen2.5-1.5B-Instruct, blind to the condition; tolerant placeholder restoration.**

| Condition | Exact (%) | Token F1 (%) | Judge (%) | Exact-judge agreement (%) |
|---|---|---|---|---|
| Unprotected | 94.5 ± 3.2 | 82.6 ± 4.5 | 78.0 ± 6.0 | 81.5 |
| Our pipeline substitution | 15.5 ± 5.2 | 8.4 ± 3.5 | 7.5 ± 3.8 | 90.0 |
| Our pipeline substitution + restore | 79.5 ± 5.8 | 73.9 ± 5.6 | 69.0 ± 6.3 | 89.5 |
| InferDPT-style | 3.0 ± 2.2 | 1.2 ± 1.3 | 0.5 ± 0.8 | 97.5 |
| InferDPT-style + restore | 11.0 ± 4.2 | 9.9 ± 3.8 | 7.5 ± 3.5 | 96.5 |
| Redaction | 7.5 ± 3.8 | 7.9 ± 3.5 | 7.5 ± 3.8 | 97.0 |
| Redaction + restore | 34.5 ± 6.7 | 32.4 ± 6.2 | 29.0 ± 6.5 | 93.5 |
