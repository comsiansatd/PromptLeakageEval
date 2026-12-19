**Real model Mistral-7B-Instruct-v0.3, entity-dependent questions on 500 English test prompts; restore = client replaces surrogates or numbered placeholders by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 94.8 ± 1.9 |
| Our pipeline substitution | 15.0 ± 3.1 |
| Our pipeline substitution + restore | 85.8 ± 3.3 |
| InferDPT-style | 3.0 ± 1.5 |
| InferDPT-style + restore | 15.6 ± 3.1 |
| Redaction | 7.2 ± 2.3 |
| Redaction + restore | 45.6 ± 4.3 |
