**Stage-3 encryption cost at LLaMA-3-8B embedding width on this host.**

| prompt tokens | AES-GCM ms, d=4096 (AES-NI) | AES-GCM ms, d=4096 (software AES) |
|---|---|---|
| 32 | 0.06 | 2.03 |
| 64 | 0.09 | 4.12 |
| 128 | 0.29 | 8.24 |
| 256 | 0.57 | 16.43 |
| 512 | 1.13 | 32.84 |
| 1024 | 2.28 | 66.81 |
| 2048 | 5.09 | 136.56 |
