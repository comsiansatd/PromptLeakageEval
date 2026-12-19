**Per-type A-Inv TRF1 predicted from recall and cell composition alone (no attack simulation), against the simulated measurement (Our pipeline, native TEE model, seed 42).**

| Identifier type | gold tokens | recall (%) | mean cell bound B | predicted A-Inv (%) | measured A-Inv (%) |
|---|---|---|---|---|---|
| MED | 174 | 35.6 | 0.925 | 84.2 | 91.4 |
| TOWN | 254 | 100.0 | 0.963 | 83.0 | 86.6 |
| CONDITION | 254 | 36.6 | 0.805 | 80.3 | 83.5 |
| SORT | 192 | 100.0 | 0.617 | 52.8 | 76.0 |
| DOB | 504 | 100.0 | 0.784 | 67.3 | 75.4 |
| STREET | 774 | 97.4 | 0.780 | 68.2 | 72.4 |
| POSTCODE | 516 | 42.6 | 0.134 | 53.7 | 64.0 |
| SALARY | 226 | 100.0 | 0.314 | 26.8 | 34.1 |
| EMAIL | 392 | 81.9 | 0.136 | 24.9 | 16.1 |
| LAST | 717 | 96.5 | 0.260 | 24.4 | 14.2 |
| FIRST | 777 | 100.0 | 0.297 | 25.3 | 8.1 |
| PHONE | 228 | 100.0 | 0.079 | 6.8 | 4.8 |
| CARD | 192 | 100.0 | 0.124 | 10.6 | 4.2 |
| PASSWORD | 48 | 100.0 | 0.127 | 10.9 | 2.1 |
| ACCOUNT | 128 | 100.0 | 0.115 | 9.8 | 0.8 |
| NHS | 117 | 100.0 | 0.110 | 9.4 | 0.0 |
| Pearson r (predicted vs measured) |  |  |  | 0.976 | MAE 8.7 |
