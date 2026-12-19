**Utility on synthetic non-PII proxy tasks (mean ± 95% CI over seeds). Proxies, not MMLU/GSM8K/XSum; run experiments/hf_utility.py on a device for the real benchmarks.**

| Task | Unprotected | Our pipeline |
|---|---|---|
| Lookup QA acc. (MMLU proxy) | 100.0 ± 0.0 | 1.3 ± 0.6 |
| Arithmetic EM (GSM8K proxy) | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Token-overlap ROUGE-L (XSum proxy) | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Mean retention (%) | 100 | 67.1 ± 0.2 |
