# Dip rule check (c9, amendment 3, A9)

Produced by `Checks/c9_dip_rule.py` (synthetic only: no openACC or other real data, event, D or label). Each candidate rule is applied through the event code (`phantomjam.events_v2.extract_run_v2` with `phantomjam.dip_rules.measure_event_rule`: A1 windows, A5 anchors, cap t_arr' + 60 s, floor 0.75 m/s). True D from the same run with every noise source off, using each car's full response. Setup and choice rule: the script's docstring.

800 runs per follower kind (seed 0), 4 pairs each; runs redrawn after a collision: ACC-like 0, human-like 0.

## Error of D per rule and follower kind

|D_est − D_true| over pairs where the event code gives a D. Label disagreement: the 1.05 / 0.95 label (grows, dies, dead band) of D_est differs from that of D_true. No D: event not found or analysed, truncation, or direct leader below the floor.

| Rule | Follower kind | Pairs | With D | No D | Median error | 95th pct error | Median signed error | Label disagreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 (reference) | ACC-like | 3200 | 2761 | 13.7% | 0.043 | 1.054 | -0.015 | 28.9% |
| R0 (reference) | human-like | 3200 | 2809 | 12.2% | 0.139 | 1.327 | -0.049 | 40.3% |
| R1 | ACC-like | 3200 | 2866 | 10.4% | 0.032 | 0.329 | -0.007 | 17.6% |
| R1 | human-like | 3200 | 2925 | 8.6% | 0.094 | 0.855 | -0.014 | 27.7% |
| R2 | ACC-like | 3200 | 2864 | 10.5% | 0.031 | 0.234 | -0.004 | 15.5% |
| R2 | human-like | 3200 | 2930 | 8.4% | 0.085 | 0.442 | +0.001 | 21.9% |
| R3 | ACC-like | 3200 | 2868 | 10.4% | 0.041 | 1.284 | -0.009 | 25.9% |
| R3 | human-like | 3200 | 2932 | 8.4% | 0.129 | 2.538 | -0.017 | 34.6% |

## Choice

Score = the larger of the ACC-like and human-like 95th-percentile errors; lowest wins; within 0.01 of the lowest is a tie, which goes to the simplest (R2, then R3, then R1).

| Rule | Score |
| --- | --- |
| R2 | 0.442 |
| R3 | 2.538 |
| R1 | 0.855 |

**Chosen rule: R2.**

## Breakdown (95th-percentile error / label disagreement)

### Measurement noise

| Rule | Kind | 2 cm/s | 5 cm/s | GPS 0.1-0.3 m/s |
| --- | --- | --- | --- | --- |
| R0 | ACC-like | 0.911 / 18% | 0.918 / 22% | 1.267 / 54% |
| R0 | human-like | 1.231 / 35% | 1.232 / 34% | 1.547 / 58% |
| R1 | ACC-like | 0.298 / 16% | 0.425 / 18% | 0.279 / 20% |
| R1 | human-like | 0.899 / 27% | 0.816 / 28% | 0.860 / 28% |
| R2 | ACC-like | 0.204 / 14% | 0.290 / 15% | 0.240 / 19% |
| R2 | human-like | 0.420 / 22% | 0.444 / 21% | 0.461 / 23% |
| R3 | ACC-like | 0.449 / 16% | 1.227 / 22% | 4.871 / 44% |
| R3 | human-like | 1.041 / 28% | 3.338 / 33% | 5.865 / 47% |

### Leader holds the low speed

| Rule | Kind | False | True |
| --- | --- | --- | --- |
| R0 | ACC-like | 1.092 / 33% | 0.986 / 24% |
| R0 | human-like | 1.365 / 43% | 1.291 / 37% |
| R1 | ACC-like | 0.392 / 17% | 0.302 / 18% |
| R1 | human-like | 0.849 / 26% | 0.876 / 29% |
| R2 | ACC-like | 0.235 / 16% | 0.230 / 14% |
| R2 | human-like | 0.460 / 22% | 0.420 / 22% |
| R3 | ACC-like | 1.345 / 29% | 1.170 / 22% |
| R3 | human-like | 2.872 / 35% | 2.273 / 34% |

### Followers oscillate before the event

| Rule | Kind | False | True |
| --- | --- | --- | --- |
| R0 | ACC-like | 0.983 / 24% | 1.150 / 42% |
| R0 | human-like | 1.286 / 38% | 1.454 / 46% |
| R1 | ACC-like | 0.123 / 12% | 0.820 / 32% |
| R1 | human-like | 0.746 / 24% | 1.013 / 36% |
| R2 | ACC-like | 0.109 / 11% | 0.453 / 28% |
| R2 | human-like | 0.310 / 19% | 0.714 / 29% |
| R3 | ACC-like | 1.209 / 22% | 1.498 / 37% |
| R3 | human-like | 2.668 / 33% | 2.366 / 38% |

### Follower position

| Rule | Kind | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| R0 | ACC-like | 0.515 / 21% | 0.870 / 25% | 1.140 / 33% | 1.365 / 38% |
| R0 | human-like | 0.674 / 19% | 1.120 / 35% | 1.380 / 48% | 1.902 / 61% |
| R1 | ACC-like | 0.180 / 12% | 0.210 / 15% | 0.374 / 18% | 0.791 / 25% |
| R1 | human-like | 0.324 / 11% | 0.474 / 22% | 0.861 / 32% | 1.229 / 46% |
| R2 | ACC-like | 0.183 / 12% | 0.205 / 14% | 0.228 / 16% | 0.307 / 20% |
| R2 | human-like | 0.327 / 10% | 0.433 / 20% | 0.463 / 25% | 0.508 / 31% |
| R3 | ACC-like | 0.347 / 14% | 1.050 / 25% | 3.156 / 32% | 4.530 / 33% |
| R3 | human-like | 0.865 / 16% | 1.423 / 34% | 4.496 / 42% | 6.833 / 47% |

### Reasons for no D

| Rule | Kind | Reason | Pairs |
| --- | --- | --- | --- |
| R0 | ACC-like | event_not_found | 332 |
| R0 | ACC-like | leader_dip_below_floor | 107 |
| R0 | human-like | event_not_found | 264 |
| R0 | human-like | leader_dip_below_floor | 127 |
| R1 | ACC-like | event_not_found | 332 |
| R1 | ACC-like | leader_dip_below_floor | 2 |
| R1 | human-like | event_not_found | 264 |
| R1 | human-like | leader_dip_below_floor | 11 |
| R2 | ACC-like | direct_leader_truncated | 2 |
| R2 | ACC-like | event_not_found | 332 |
| R2 | ACC-like | follower_truncated | 2 |
| R2 | human-like | direct_leader_truncated | 2 |
| R2 | human-like | event_not_found | 264 |
| R2 | human-like | follower_truncated | 2 |
| R2 | human-like | leader_dip_below_floor | 2 |
| R3 | ACC-like | event_not_found | 332 |
| R3 | human-like | direct_leader_truncated | 1 |
| R3 | human-like | event_not_found | 264 |
| R3 | human-like | follower_truncated | 1 |
| R3 | human-like | leader_dip_below_floor | 2 |
