**Entity QA answers of qa_mistral7B_run1 scored three ways; judge = Qwen/Qwen2.5-1.5B-Instruct, blind to the condition; tolerant placeholder restoration.**

| Condition | Exact (%) | Token F1 (%) | Judge (%) | Exact-judge agreement (%) |
|---|---|---|---|---|
| Unprotected | 95.5 ± 2.8 | 73.8 ± 4.8 | 75.0 ± 6.0 | 77.5 |
| Our pipeline substitution | 12.5 ± 4.7 | 7.4 ± 3.0 | 7.0 ± 3.8 | 92.5 |
| Our pipeline substitution + restore | 85.0 ± 5.0 | 69.1 ± 5.6 | 70.5 ± 6.2 | 84.5 |
| InferDPT-style | 0.5 ± 0.8 | 0.3 ± 0.3 | 4.5 ± 2.7 | 95.0 |
| InferDPT-style + restore | 15.5 ± 4.8 | 9.6 ± 3.5 | 14.0 ± 4.8 | 91.5 |
| Redaction | 6.5 ± 3.2 | 5.2 ± 2.9 | 16.5 ± 5.2 | 87.0 |
| Redaction + restore | 44.5 ± 7.0 | 29.8 ± 5.6 | 34.0 ± 6.5 | 67.5 |
