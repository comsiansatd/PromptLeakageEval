**Entity QA answers of qa_q1.5B_run1 scored three ways; judge = Qwen/Qwen2.5-1.5B-Instruct, blind to the condition; tolerant placeholder restoration.**

| Condition | Exact (%) | Token F1 (%) | Judge (%) | Exact-judge agreement (%) |
|---|---|---|---|---|
| Unprotected | 93.0 ± 5.0 | 83.1 ± 6.2 | 77.0 ± 8.5 | 76.0 |
| Our pipeline substitution | 20.0 ± 8.0 | 14.8 ± 6.8 | 12.0 ± 6.5 | 92.0 |
| Our pipeline substitution + restore | 79.0 ± 8.0 | 74.4 ± 7.4 | 69.0 ± 9.0 | 88.0 |
| InferDPT-style | 2.0 ± 2.5 | 0.3 ± 0.5 | 0.0 ± 0.0 | 98.0 |
| InferDPT-style + restore | 15.0 ± 7.0 | 14.7 ± 6.7 | 13.0 ± 6.5 | 98.0 |
| Redaction | 13.0 ± 6.5 | 14.0 ± 7.0 | 12.0 ± 6.5 | 99.0 |
| Redaction + restore | 44.0 ± 10.0 | 39.6 ± 8.9 | 36.0 ± 9.5 | 92.0 |
