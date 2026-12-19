**Real model Qwen2.5-7B-Instruct, entity-dependent questions on 500 English test prompts; restore = client replaces surrogates or numbered placeholders by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 98.8 ± 0.9 |
| Our pipeline substitution | 15.2 ± 3.1 |
| Our pipeline substitution + restore | 92.8 ± 2.3 |
| InferDPT-style | 2.6 ± 1.4 |
| InferDPT-style + restore | 23.2 ± 3.8 |
| Redaction | 7.6 ± 2.3 |
| Redaction + restore | 54.6 ± 4.4 |
