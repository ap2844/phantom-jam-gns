# Direct-leader dip floor check (c8, amendment 2, A6)

Produced by `Checks/c8_dip_floor.py` (same method as `Checks/c6_prereg_numbers.py`, part 1: 20 s recovering cosine dip, true D = 1, independent white speed noise on leader and follower, depth = mean of the 5 s before the dip minus the minimum, 20000 draws, seed 0). Synthetic only: no openACC data, event, D or label was used.

Rule (A6): the floor is the smallest listed dip whose 95% range of D at 2 cm/s noise stays within 1 ± 0.05.

| Leader dip (m/s) | 95% range of D, 2 cm/s | Within 1 ± 0.05 | 95% range of D, 5 cm/s | Within 1 ± 0.05 |
| --- | --- | --- | --- | --- |
| 0.5 | 0.946 to 1.058 | no | 0.889 to 1.128 | no |
| 0.75 | 0.962 to 1.040 | yes | 0.918 to 1.091 | no |
| 1.0 | 0.970 to 1.031 | yes | 0.935 to 1.071 | no |
| 1.5 | 0.979 to 1.021 | yes | 0.954 to 1.050 | yes |
| 2.0 | 0.984 to 1.016 | yes | 0.964 to 1.038 | yes |

**Chosen floor: 0.75 m/s** (2 cm/s column).
