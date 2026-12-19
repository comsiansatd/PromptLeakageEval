**Buffer residency on the native TEE path (as modelled by secure.Enclave and simulation.Env).**

| Buffer | Location | Lifetime | Readable by |
|---|---|---|---|
| Prompt x, mask m | sanitiser (normal world) | ≈ Stage 1-3 time | A_kern |
| Sanitised prompt x~ | sanitiser (normal world) | ≈ Stage 1-3 time | A_kern |
| Embeddings E | sanitiser (normal world) | until Stage 3 | A_kern |
| Ciphertext E* | shared buffer | transfer only | all (ciphertext only) |
| Activations, logits | secure heap | generation | none in scope |
| KV cache, n ≤ 512 | secure heap | generation | none in scope |
| KV pages, n > 512 | normal world, AES-GCM | generation | all (ciphertext + access pattern) |
| Output y | host app (normal world) | application | A_API, A_mem |
