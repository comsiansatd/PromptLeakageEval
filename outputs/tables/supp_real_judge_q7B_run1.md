**Entity QA answers of qa_q7B_run1 scored three ways; judge = Qwen/Qwen2.5-1.5B-Instruct, blind to the condition; tolerant placeholder restoration.**

| Condition | Exact (%) | Token F1 (%) | Judge (%) | Exact-judge agreement (%) |
|---|---|---|---|---|
| Unprotected | 98.5 ± 1.8 | 87.0 ± 3.8 | 78.0 ± 6.2 | 76.5 |
| Our pipeline substitution | 14.0 ± 4.8 | 9.1 ± 3.6 | 7.5 ± 3.8 | 91.5 |
| Our pipeline substitution + restore | 92.0 ± 3.5 | 83.6 ± 4.3 | 74.5 ± 6.3 | 82.5 |
| InferDPT-style | 3.0 ± 2.2 | 0.4 ± 0.5 | 1.5 ± 1.5 | 97.5 |
| InferDPT-style + restore | 19.0 ± 5.0 | 19.1 ± 4.9 | 16.5 ± 5.0 | 96.5 |
| Redaction | 6.5 ± 3.2 | 8.5 ± 3.4 | 5.0 ± 3.2 | 98.5 |
| Redaction + restore | 56.0 ± 6.5 | 47.9 ± 6.1 | 37.0 ± 6.8 | 81.0 |
