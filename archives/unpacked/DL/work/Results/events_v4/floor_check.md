# Direct-leader dip floor per external dataset (c8 at measured noise, amendment 3, A10)

Produced by `Checks/c8_dip_floor.py --datasets` (c6 method, 5000 draws, seed 0, true D = 1). Noise: each dataset's measured speed noise per sampling step (`Results/stats/<name>/noise.json`, the larger of the second-difference and 5 s moving-average estimates on steady stretches). 1 s data: noise at the 1 s samples, then linear interpolation to 0.1 s. Synthetic, plus leader-only slowdown depths; no event, D or label.

Rule: floor = the smallest dip whose 95% range of D stays within 1 ± 0.05 (the largest such floor over a dataset's sampling steps). Excluded if fewer than 5 platoon-leader v2 slowdowns have a depth at or above the floor.

| Dataset | Step (s) | Noise (m/s) | 0.5 m/s | 0.75 m/s | 1.0 m/s | 1.5 m/s | 2.0 m/s | 3.0 m/s | 4.0 m/s | 5.0 m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uga_ev | 0.1 | 0.0377 | 0.909–1.097 | 0.935–1.068 | 0.949–1.054 | 0.964–1.037 ✓ | 0.972–1.029 ✓ | 0.981–1.020 ✓ | 0.985–1.015 ✓ | 0.988–1.012 ✓ |
| cats_acc | 0.1 | 0.0453 | 0.896–1.113 | 0.925–1.081 | 0.941–1.063 | 0.958–1.045 ✓ | 0.967–1.034 ✓ | 0.977–1.023 ✓ | 0.982–1.018 ✓ | 0.986–1.015 ✓ |
| cats_acc | 1.0 | 0.0228 | 0.898–1.112 | 0.928–1.075 | 0.945–1.057 | 0.960–1.041 ✓ | 0.969–1.033 ✓ | 0.978–1.023 ✓ | 0.983–1.017 ✓ | 0.986–1.014 ✓ |
| cats_platoon | 1.0 | 0.0443 | 0.827–1.209 | 0.873–1.143 | 0.900–1.108 | 0.930–1.073 | 0.946–1.056 | 0.961–1.041 ✓ | 0.969–1.032 ✓ | 0.975–1.027 ✓ |
| carma1 | 0.1 | 0.0234 | 0.939–1.064 | 0.957–1.046 ✓ | 0.966–1.035 ✓ | 0.976–1.024 ✓ | 0.982–1.019 ✓ | 0.987–1.013 ✓ | 0.990–1.010 ✓ | 0.992–1.008 ✓ |

✓: within 1 ± 0.05.

| Dataset | Floor (m/s) | Leader slowdowns (v2) | At or above the floor | Verdict |
| --- | --- | --- | --- | --- |
| uga_ev | 1.5 | 36 | 36 | kept |
| cats_acc | 1.5 | 48 | 48 | kept |
| cats_platoon | 3.0 | 9 | 4 | excluded: almost no leader dip clears the floor |
| carma1 | 0.75 | 23 | 23 | kept |
