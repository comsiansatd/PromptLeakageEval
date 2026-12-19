**Entity answers of the 500-prompt runs judged by microsoft/Phi-3.5-mini-instruct (another model family), blind to the condition and in shuffled order; agreement = share of answers where judge and exact containment agree.**

| Model | Condition | Exact (%) | Phi-3.5 judge (%) | Agreement (%) |
|---|---|---|---|---|
| Qwen2.5-7B | InferDPT-style | 2.6 ± 1.3 | 0.8 ± 0.7 | 98.2 |
| Qwen2.5-7B | InferDPT-style + restore | 23.2 ± 3.5 | 22.0 ± 3.5 | 97.6 |
| Qwen2.5-7B | Redaction | 7.6 ± 2.3 | 11.4 ± 2.8 | 95.4 |
| Qwen2.5-7B | Redaction + restore | 54.6 ± 4.5 | 50.6 ± 4.5 | 87.2 |
| Qwen2.5-7B | Redaction, typed | 6.4 ± 2.2 | 10.4 ± 2.8 | 96.0 |
| Qwen2.5-7B | Redaction, typed + restore | 91.2 ± 2.4 | 90.6 ± 2.7 | 91.0 |
| Qwen2.5-7B | Our pipeline substitution | 15.2 ± 3.0 | 8.8 ± 2.4 | 91.6 |
| Qwen2.5-7B | Our pipeline substitution + restore | 92.8 ± 2.3 | 89.6 ± 2.8 | 94.8 |
| Qwen2.5-7B | Unprotected | 98.8 ± 1.0 | 93.0 ± 2.2 | 93.4 |
| Mistral-7B | InferDPT-style | 3.0 ± 1.4 | 1.2 ± 0.9 | 97.8 |
| Mistral-7B | InferDPT-style + restore | 15.6 ± 3.3 | 12.2 ± 2.8 | 95.8 |
| Mistral-7B | Redaction | 7.2 ± 2.3 | 7.2 ± 2.3 | 99.2 |
| Mistral-7B | Redaction + restore | 45.6 ± 4.4 | 36.4 ± 4.2 | 89.6 |
| Mistral-7B | Redaction, typed | 7.0 ± 2.1 | 9.4 ± 2.4 | 97.2 |
| Mistral-7B | Redaction, typed + restore | 88.6 ± 2.7 | 84.8 ± 3.2 | 93.8 |
| Mistral-7B | Our pipeline substitution | 15.0 ± 3.2 | 8.6 ± 2.4 | 91.6 |
| Mistral-7B | Our pipeline substitution + restore | 85.8 ± 2.9 | 80.0 ± 3.6 | 92.6 |
| Mistral-7B | Unprotected | 94.8 ± 1.8 | 86.8 ± 2.9 | 91.2 |
