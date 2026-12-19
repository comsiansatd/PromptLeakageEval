**Paired bootstrap (10,000 resamples of prompts within each seed) of the TRF1 difference between Our pipeline (native TEE model) and a comparator; negative = Our pipeline leaks less.**

| Comparator | Attack | Our pipeline minus comparator (pp) | 95% bootstrap CI | p (two-sided) | p (Holm, six attacks) |
|---|---|---|---|---|---|
| InferDPT-style | A-Sfx | +10.5 | [+9.9, +11.1] | <0.001 | <0.001 |
| InferDPT-style | A-Inv | +8.7 | [+8.2, +9.3] | <0.001 | <0.001 |
| InferDPT-style | A-KV | -34.1 | [-34.8, -33.5] | <0.001 | <0.001 |
| InferDPT-style | A-Act | -35.3 | [-35.9, -34.6] | <0.001 | <0.001 |
| InferDPT-style | A-Tim | -0.4 | [-0.7, -0.1] | 0.016 | 0.016 |
| InferDPT-style | A-Adapt | +7.4 | [+6.8, +8.0] | <0.001 | <0.001 |
| PrivacyAsst-style | A-Sfx | +0.3 | [-0.0, +0.7] | 0.084 | 0.252 |
| PrivacyAsst-style | A-Inv | -0.2 | [-0.5, +0.2] | 0.307 | 0.614 |
| PrivacyAsst-style | A-KV | -43.5 | [-44.3, -42.6] | <0.001 | <0.001 |
| PrivacyAsst-style | A-Act | -44.9 | [-45.7, -44.0] | <0.001 | <0.001 |
| PrivacyAsst-style | A-Tim | -3.1 | [-3.4, -2.7] | <0.001 | <0.001 |
| PrivacyAsst-style | A-Adapt | -0.0 | [-0.2, +0.1] | 0.557 | 0.614 |
