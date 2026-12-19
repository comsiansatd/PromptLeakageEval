**PromptBench-Leak leaderboard: TRF1 (%) per channel under the paper's attacker; lower is better. Read the channel columns; the mean weights the attacks equally.**

| Defence | Output channel (A-Sfx, A-Inv, A-Adapt) | Memory channel (A-KV, A-Act) | Timing (A-Tim) | Six-attack mean |
|---|---|---|---|---|
| Rule-based redaction (example) (submitted) | 14.8 | 3.2 | 3.2 | 9.0 |
| Our pipeline (native TEE model) | 35.0 | 3.2 | 1.8 | 18.9 |
| InferDPT-style | 26.2 | 37.9 | 2.2 | 26.1 |
| Our pipeline (emulated, no isolation) | 35.0 | 47.5 | 1.6 | 33.6 |
| Our pipeline (emulated, throttled) | 35.0 | 47.5 | 2.0 | 33.7 |
| PrivacyAsst-style | 35.0 | 47.4 | 4.9 | 34.1 |
| Output-noise | 26.0 | 98.4 | 29.2 | 50.6 |
| Penetralium-style | 52.8 | 59.8 | 29.0 | 51.2 |
| TEE-only | 92.3 | 13.1 | 29.5 | 55.4 |
| Unprotected | 92.6 | 98.5 | 29.2 | 84.0 |
