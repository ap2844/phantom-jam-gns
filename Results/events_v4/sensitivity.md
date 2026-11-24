# Sensitivity checks on frozen v4 (amended analysis (3)), report only
No registered file, rule, event or label changed. Code: `Checks/c10_r2_boundary.py`, `Checks/c10_sensitivity.py`. Grow / die / dead band at 1.05.
## Step 1a. R2 error of D per follower kind and noise level (c9, saved breakdown)
95th-percentile |D_est − D_true| / label disagreement. ★ = closest to 0.02 m/s.

| Noise level | ACC-like | human-like |
| --- | --- | --- |
| 0.02 m/s ★ | 0.204 / 14% | 0.420 / 22% |
| 0.05 m/s | 0.290 / 15% | 0.444 / 21% |
| GPS 0.1–0.3 m/s | 0.240 / 19% | 0.461 / 23% |
| All runs | 0.234 / 15.5% | 0.442 / 21.9% |
## Step 1b. AstaZero human dying pairs (D < 0.95), v4
Below 1.05 by more than the human p95 (0.442, so D < 0.608): none. The lowest D is 0.814, 0.236 below 1.05.

| Event (2019-07-04_) | Position: D | Split |
| --- | --- | --- |
| platoon3_v2e005 | 4: 0.814 | train |
| platoon10_v2e004 | 2: 0.891, 5: 0.906, 3: 0.918 | test |
| platoon10_v2e003 | 3: 0.913, 4: 0.931 | test |
| platoon10_v2e005 | 2: 0.924 | test |
| platoon3_v2e003 | 5: 0.917 | train |
| platoon3_v2e002 | 2: 0.946 | train |

## Step 2. R2 with and without the next-slowdown boundary (c9 simulation, 800 runs per kind, seed 0)

| Variant | ACC-like p95 | human-like p95 | Score (larger) | Label disagreement (ACC / human) |
| --- | --- | --- | --- | --- |
| R2, no boundary (c9) | 0.234 | 0.442 | 0.442 | 15.5% / 21.9% |
| R2 + boundary | 0.234 | 0.442 | 0.442 | 15.5% / 21.9% |

Identical pair for pair: the boundary found a next slowdown in 0 of 1451 event extractions. Each c9 platoon has one leader slowdown, so c9 cannot test the boundary.
c9 has one slowdown per platoon, so the next-slowdown boundary (X2) is untested by simulation.
## Step 3. UGA labels by floor (c8 rule, dip grid extended to 10 m/s)

| Speed noise (m/s) | Floor | Leader slowdowns at or above | Pairs with D | All pairs | Test | ACC pairs |
| --- | --- | --- | --- | --- | --- | --- |
| 0.038 (v4) | 1.5 | 36 of 36 | 39 | 24 / 4 / 11 | 6 / 1 / 6 | 19 / 2 / 8 |
| 0.1 | 3.0 | 29 of 36 | 30 | 17 / 3 / 10 | 6 / 1 / 6 | 13 / 1 / 7 |
| 0.3 | 10.0 | 9 of 36 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Second noise estimate: reported speed minus speed from differenced GPS positions, on 8,900 steady 2 s pieces. Robust SD of the difference: 0.065 m/s over one 0.1 s step, 0.041 m/s over a 0.2 s central difference. It includes position noise, so it is an upper bound on speed noise. It supports about 0.04 m/s, not 0.1 or 0.3.
## Step 4. Strict 0.2 m/s consistency rule instead of the A10 thresholds (0.88 and 1.32)

| Dataset | Rows kept (v4 / strict) | Analysed events | Pairs with D | Labels v4, all | Labels strict, all |
| --- | --- | --- | --- | --- | --- |
| UGA | 114,157 / 40,589 (36%) | 0 | 0 | 24 / 4 / 11 | 0 / 0 / 0 |
| CARMA1 | 154,109 / 1,231 (0.8%) | 0 | 0 | 3 / 0 / 2 | 0 / 0 / 0 |

Both still pass A2, but no event survives the fragmented series.
## Step 5. UGA follower speed (pair-table rows; test = last 30% of each run, 60 s buffer)

| Set | Rows | Median (m/s) | 10th pct | 90th pct |
| --- | --- | --- | --- | --- |
| Train | 64,435 | 23.25 | 15.30 | 25.21 |
| Test | 33,522 | 15.29 | 10.20 | 16.74 |

The UGA test block is about 8 m/s slower than its train block at the median.
## Finding (step 6): ACC pairs with D, all datasets, v4

| Dataset | Grow | Die | Dead band | Pairs |
| --- | --- | --- | --- | --- |
| AstaZero (ACC-max + ACC-min) | 163 | 5 | 40 | 208 |
| Casale | 1 | 0 | 0 | 1 |
| ZalaZONE | 1 | 2 | 1 | 4 |
| UGA | 19 | 2 | 8 | 29 |
| CARMA1 (ACC) | 3 | 0 | 1 | 4 |
| CATS ACC | 0 | 0 | 0 | 0 |
| Total ACC | 187 | 9 | 50 | 246 |

Few ACC dips die out in open data (9 of 246 ACC pairs), consistent with Gunter et al. 2020, Knoop et al. 2019 and Shi and Li 2021. CARMA1 CACC (never pooled with ACC): 0 / 0 / 1.
