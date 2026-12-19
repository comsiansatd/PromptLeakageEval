**Non-uniform channel sensitivity: 1000 Latin-hypercube draws of six channel parameters, each varied independently; 60 English test prompts per draw (new sample per draw).**

| Quantity | Value |
|---|---|
| Spearman rho of the defence ordering with the default setting, median [5th, 95th pct] | 0.98 [0.92, 1.00] |
| Draws with rho >= 0.9 (%) | 99.2 |
| Draws where Our pipeline (native TEE model) has the lowest six-attack mean (%) | 100.0 |
| Draws where Our pipeline's six-attack mean is below InferDPT-style's (%) | 100.0 |
| Draws where Our pipeline leaks more than InferDPT-style on the output attacks (%) | 100.0 |
| Draws where Our pipeline leaks less than InferDPT-style on the memory attacks (%) | 100.0 |
