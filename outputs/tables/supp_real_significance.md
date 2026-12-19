**Paired bootstrap over prompts (10,000 resamples) for the main contrasts of Table 8.**

| Model | Contrast (percentage points) | Difference | 95% CI | p (two-sided) | p (Holm, per model) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | Output, inverted: Our pipeline minus InferDPT-style | +7.1 | [+3.7, +10.7] | <0.001 | <0.001 |
| Qwen2.5-0.5B | Output, inverted: Our pipeline minus Redaction | +7.1 | [+2.8, +11.2] | <0.001 | 0.002 |
| Qwen2.5-0.5B | KV, no isolation: Our pipeline minus Redaction | +30.6 | [+27.3, +33.6] | <0.001 | <0.001 |
| Qwen2.5-0.5B | QA restored: Our pipeline minus Redaction | +45.0 | [+36.5, +53.5] | <0.001 | <0.001 |
| Qwen2.5-0.5B | QA restored: Our pipeline minus InferDPT-style | +68.5 | [+61.0, +75.5] | <0.001 | <0.001 |
| Qwen2.5-0.5B | QA restored: Our pipeline minus typed redaction | +5.5 | [-1.5, +12.5] | 0.138 | 0.138 |
| Qwen2.5-0.5B | QA restored: typed minus opaque redaction | +39.5 | [+32.0, +47.0] | <0.001 | <0.001 |
| Qwen2.5-1.5B | Output, inverted: Our pipeline minus InferDPT-style | +13.4 | [+8.5, +19.3] | <0.001 | <0.001 |
| Qwen2.5-1.5B | Output, inverted: Our pipeline minus Redaction | +8.6 | [+4.0, +13.5] | <0.001 | <0.001 |
| Qwen2.5-1.5B | KV, no isolation: Our pipeline minus Redaction | +32.6 | [+27.4, +37.1] | <0.001 | <0.001 |
| Qwen2.5-1.5B | QA restored: Our pipeline minus Redaction | +35.0 | [+23.0, +46.0] | <0.001 | <0.001 |
| Qwen2.5-1.5B | QA restored: Our pipeline minus InferDPT-style | +64.0 | [+54.0, +74.0] | <0.001 | <0.001 |
| Qwen2.5-1.5B | QA restored: Our pipeline minus typed redaction | +14.0 | [+2.0, +26.0] | 0.029 | 0.029 |
| Qwen2.5-1.5B | QA restored: typed minus opaque redaction | +21.0 | [+11.0, +31.0] | <0.001 | <0.001 |
| Qwen2.5-7B | Output, inverted: Our pipeline minus InferDPT-style | +15.4 | [+13.7, +17.1] | <0.001 | <0.001 |
| Qwen2.5-7B | Output, inverted: Our pipeline minus Redaction | +13.9 | [+12.4, +15.4] | <0.001 | <0.001 |
| Qwen2.5-7B | KV, no isolation: Our pipeline minus Redaction | +31.4 | [+30.1, +32.6] | <0.001 | <0.001 |
| Qwen2.5-7B | QA restored: Our pipeline minus Redaction | +38.2 | [+33.4, +43.0] | <0.001 | <0.001 |
| Qwen2.5-7B | QA restored: Our pipeline minus InferDPT-style | +69.6 | [+65.2, +73.8] | <0.001 | <0.001 |
| Qwen2.5-7B | QA restored: Our pipeline minus typed redaction | +1.6 | [-1.6, +4.8] | 0.353 | 0.353 |
| Qwen2.5-7B | QA restored: typed minus opaque redaction | +36.6 | [+32.2, +40.8] | <0.001 | <0.001 |
| Mistral-7B | Output, inverted: Our pipeline minus InferDPT-style | +17.0 | [+15.4, +18.8] | <0.001 | <0.001 |
| Mistral-7B | Output, inverted: Our pipeline minus Redaction | +16.3 | [+14.8, +17.9] | <0.001 | <0.001 |
| Mistral-7B | KV, no isolation: Our pipeline minus Redaction | +31.4 | [+30.2, +32.6] | <0.001 | <0.001 |
| Mistral-7B | QA restored: Our pipeline minus Redaction | +40.2 | [+35.2, +45.2] | <0.001 | <0.001 |
| Mistral-7B | QA restored: Our pipeline minus InferDPT-style | +70.2 | [+65.6, +74.6] | <0.001 | <0.001 |
| Mistral-7B | QA restored: Our pipeline minus typed redaction | -2.8 | [-6.6, +1.0] | 0.165 | 0.165 |
| Mistral-7B | QA restored: typed minus opaque redaction | +43.0 | [+38.2, +47.8] | <0.001 | <0.001 |
