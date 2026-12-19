**Real model, entity-dependent questions on 200 English test prompts; restore = client replaces surrogates, or placeholders in any bracket, case, or spacing, by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 98.5 ± 1.8 |
| Our pipeline substitution | 14.0 ± 4.8 |
| Our pipeline substitution + restore | 92.0 ± 3.5 |
| InferDPT-style | 3.0 ± 2.2 |
| InferDPT-style + restore | 19.0 ± 5.0 |
| Redaction | 6.5 ± 3.2 |
| Redaction + restore | 56.0 ± 6.5 |
