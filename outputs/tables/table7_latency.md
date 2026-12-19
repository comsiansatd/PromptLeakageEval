**Latency breakdown on this host, ProxyLM, 128 input and 64 output tokens, 5 runs; slot = 21.67 ms (p99). Not device measurements.**

| Component | ms (AES-NI) | % of baseline | ms (software AES) | % of baseline |
|---|---|---|---|---|
| Unprotected end-to-end | 1355.7 ± 43.8 | 100 | 1355.7 ± 43.8 | 100 |
| NER + regex | 2.65 ± 0.53 | 0.2 | 2.65 ± 0.53 | 0.2 |
| Fragmentation | 0.30 ± 0.05 | 0.0 | 0.30 ± 0.05 | 0.0 |
| DP substitution | 0.13 ± 0.14 | 0.0 | 0.13 ± 0.14 | 0.0 |
| Embedding encryption (+ TEE decrypt) | 0.22 ± 0.04 | 0.0 | 2.90 ± 0.00 | 0.2 |
| Constant-time padding (64 tok) | 194.98 ± 20.42 | 14.4 | 194.98 ± 20.42 | 14.4 |
| KL monitor | 2.13 ± 0.42 | 0.2 | 2.13 ± 0.42 | 0.2 |
| KV eviction | 0.54 ± 0.13 | 0.0 | 35.69 ± 8.69 | 2.6 |
| Total overhead | 200.9 ± 20.7 | 14.8 | 238.8 ± 23.8 | 17.6 |
