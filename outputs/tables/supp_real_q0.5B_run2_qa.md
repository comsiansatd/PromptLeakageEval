**Real model, entity-dependent questions on 200 English test prompts; restore = client replaces surrogates, or placeholders in any bracket, case, or spacing, by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 91.0 ± 4.2 |
| Our pipeline substitution | 17.5 ± 5.0 |
| Our pipeline substitution + restore | 81.0 ± 5.5 |
| InferDPT-style | 3.0 ± 2.2 |
| InferDPT-style + restore | 11.0 ± 4.3 |
| Redaction | 6.0 ± 3.2 |
| Redaction + restore | 41.0 ± 6.8 |
