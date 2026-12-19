**Real model, entity-dependent questions on 200 English test prompts; restore = client replaces surrogates, or placeholders in any bracket, case, or spacing, by the originals.**

| Condition | Entity QA accuracy (%) |
|---|---|
| Unprotected | 95.5 ± 2.8 |
| Our pipeline substitution | 12.5 ± 4.7 |
| Our pipeline substitution + restore | 85.0 ± 5.0 |
| InferDPT-style | 0.5 ± 0.8 |
| InferDPT-style + restore | 15.5 ± 4.8 |
| Redaction | 6.5 ± 3.2 |
| Redaction + restore | 44.5 ± 7.0 |
