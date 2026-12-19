**Real model on the host CPU (2 threads), 40 English test prompts, 64 output tokens; mean ± SD over prompts. Isolation is not included.**

| Quantity | Value |
|---|---|
| Natural per-token decode latency (ms) | 100.7 ± 13.6 |
| Constant-time slot, 99th percentile (ms) | 125.6 |
| Unprotected request, 64 output tokens (ms) | 9615.4 ± 4352.2 |
| Detection and substitution (ms) | 15.1 ± 17.9 |
| Embedding encryption and decryption (ms) | 2.4 ± 3.8 |
| Constant-time padding (ms) | 1456.2 ± 824.3 |
| Protected request (ms) | 11269.3 ± 4099.0 |
| Total overhead (%) | 17.2 |
| Slot overruns (%) | 4.2 |
| Process memory with model (MiB) | 3285 |
