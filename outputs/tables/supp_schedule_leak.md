**What the sensitivity-weighted schedule reveals, eps=1.5, T_sch=0.7. (a) from one surrogate; (b) from the schedule itself, given to the attacker.**

| Quantity | Value |
|---|---|
| Flagged tokens (English test split) | 22323 |
| Relative budget n_sens*eps_t/eps, median [5th, 95th percentile] | 1.02 [0.67, 1.37] |
| (a) TV distance, scheduled vs uniform budget, median | 0.0003 |
| (a) TV distance, 95th percentile | 0.0013 |
| (a) TV distance, maximum | 0.0054 |
| (b) Type accuracy from the schedule (%) | 37.6 |
| (b) Type accuracy, most frequent type (%) | 15.8 |
| (b) Mutual information, schedule bin and type (bits) | 1.363 |
| (b) Entropy of the type (bits) | 3.608 |
