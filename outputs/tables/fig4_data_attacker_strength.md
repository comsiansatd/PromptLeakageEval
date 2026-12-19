**Six-attack mean TRF1 (%) under a weaker and a stronger simulated attacker (600 prompts x 5 seeds). Spearman rank correlation of the defence ordering with the default: weak 0.967, strong 1.000. Levels: {'weak': {'echo_rate': 0.6, 'inversion_rate': 0.65, 'kv_inversion_rate': 0.75, 'act_noise': 0.7, 'tee_only_window_catch': 0.1, 'timing_hit_gain_ms': 0.75}, 'default': {}, 'strong': {'echo_rate': 0.95, 'inversion_rate': 0.97, 'kv_inversion_rate': 1.0, 'act_noise': 0.15, 'tee_only_window_catch': 0.4, 'timing_hit_gain_ms': 3.0}}**

| Defence | weak | default | strong | rank weak | rank default | rank strong |
|---|---|---|---|---|---|---|
| Unprotected | 73.9 ± 0.7 | 84.0 ± 0.3 | 88.7 ± 0.2 | 9 | 9 | 9 |
| TEE-only | 45.8 ± 0.6 | 55.4 ± 0.4 | 63.0 ± 0.3 | 8 | 8 | 8 |
| Output-noise | 44.6 ± 0.5 | 50.6 ± 0.5 | 53.0 ± 0.5 | 7 | 6 | 6 |
| InferDPT-style | 24.3 ± 0.9 | 26.1 ± 0.7 | 26.7 ± 0.7 | 2 | 2 | 2 |
| PrivacyAsst-style | 31.5 ± 0.8 | 34.1 ± 0.9 | 35.3 ± 0.9 | 5 | 5 | 5 |
| Penetralium-style | 41.7 ± 0.9 | 51.2 ± 0.5 | 57.7 ± 0.7 | 6 | 7 | 7 |
| Our pipeline (native TEE model) | 17.4 ± 0.6 | 18.9 ± 0.6 | 19.6 ± 0.6 | 1 | 1 | 1 |
| Our pipeline (emulated, no isolation) | 31.2 ± 1.0 | 33.6 ± 0.9 | 34.6 ± 0.8 | 4 | 3 | 3 |
| Our pipeline (emulated, throttled) | 31.2 ± 1.0 | 33.7 ± 0.9 | 34.7 ± 0.8 | 3 | 4 | 4 |
