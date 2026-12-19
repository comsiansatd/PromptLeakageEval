**Real model, entity-dependent questions on 200 English test prompts; restore = client replaces surrogates, or placeholders in any bracket, case, or spacing, by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 94.5 ± 3.2 |
| Our pipeline substitution | 15.5 ± 5.2 |
| Our pipeline substitution + restore | 79.5 ± 5.8 |
| InferDPT-style | 3.0 ± 2.2 |
| InferDPT-style + restore | 11.0 ± 4.2 |
| Redaction | 7.5 ± 3.8 |
| Redaction + restore | 34.5 ± 6.7 |
