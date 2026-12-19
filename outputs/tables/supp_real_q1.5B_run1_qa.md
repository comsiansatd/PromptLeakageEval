**Real model, entity-dependent questions on 100 English test prompts; restore = client replaces surrogates, or placeholders in any bracket, case, or spacing, by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 93.0 ± 5.0 |
| Our pipeline substitution | 20.0 ± 8.0 |
| Our pipeline substitution + restore | 79.0 ± 8.0 |
| InferDPT-style | 2.0 ± 2.5 |
| InferDPT-style + restore | 15.0 ± 7.0 |
| Redaction | 13.0 ± 6.5 |
| Redaction + restore | 44.0 ± 10.0 |
