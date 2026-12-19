**Attacks and how this package reproduces them.**

| ID | Attack | What the adversary observes | Reproduction |
|---|---|---|---|
| A-Sfx | Suffix extraction | output tokens, face value | simulated channel (echo rate) |
| A-Inv | LM inversion | output tokens + Bayesian inversion of the mechanism | simulated channel |
| A-KV | KV-cache scrape | normal-world KV memory | simulated memory view (secure.Enclave) |
| A-Act | Embedding probe | embedding / activation buffers, NN inversion with noise | simulated |
| A-Tim | Timing (prefix-cache hit) | per-probe decode latency, constant-time slot | simulated latency model |
| A-Adapt | Adaptive multi-query | T re-submissions, posterior accumulation, KL monitor (detection 0.12) | simulated black-box |
