**Word-level recall on the 127 TAB test documents (first annotator), for words in spans that must be masked (DIRECT or QUASI identifiers); per-type recall with the number of such words in brackets.**

| Detector | Recall (%) [95% CI, docs] | Precision (%) | PERSON (2985) | CODE (372) | LOC (472) | ORG (1723) | DEM (314) | DATETIME (6750) | QUANTITY (394) | MISC (465) |
|---|---|---|---|---|---|---|---|---|---|---|
| This paper's detector (trained on synthetic prompts) | 58.0 [56.3, 59.8] | 53.7 | 43.1 | 40.3 | 64.4 | 54.3 | 11.8 | 73.5 | 12.4 | 20.4 |
| GLiNER PII (urchade/gliner_multi_pii-v1) | 80.3 [77.7, 82.6] | 53.5 | 95.9 | 42.5 | 80.7 | 82.5 | 33.1 | 83.0 | 53.8 | 16.1 |
| Microsoft Presidio (spaCy en_core_web_sm) | 80.2 [78.1, 82.3] | 54.2 | 74.0 | 8.9 | 83.1 | 77.1 | 44.3 | 97.5 | 17.0 | 11.6 |
