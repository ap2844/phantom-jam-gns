# Benchmark 5: chain-mode replay (exploratory, post hoc)

When each follower follows the **simulated** car ahead, does a dip grow down the platoon as it did on the road? Definitions: `Docs/chain_mode_plan.md`, committed before any result. No pass or fail; nothing trained or tuned.

**21 events from 4 runs** (2 ACC-max, 15 ACC-min, 4 human), amended analysis (3) test set, which had already been seen. Excluded events: 0 (none).

## What came out

- On the road the median dip grows from 1.11 times the leader's at position 2 to 1.61 at position 5. The five neural models also grow it, to 1.47 to 1.56 at position 5, and every one of their medians is below the measured one at positions 2 to 5.
- IDM-veh grows it far less: 0.99 at position 2, 1.09 at position 5.
- Over events, the Spearman of simulated against measured P_5 is 0.92 to 0.95 for the neural models and 0.80 for IDM-veh. Their intervals overlap widely and no difference between models is tested here.
- Chaining costs accuracy: the neural models' MAE of P_5 is 0.09 to 0.16 in chain mode against 0.04 to 0.06 in pair mode.

P_k = dip depth of the car at position k ÷ the platoon leader's recorded dip depth (median leader dip 8.2 m/s). The gate (pair mode reproduces the stored D̂) is in `gate.md`.

## 1. Growth curve: median P_k over events

![Growth curves](growth_curve.png)

|  | position 2 | position 3 | position 4 | position 5 |
| --- | --- | --- | --- | --- |
| measured | 1.114 | 1.366 | 1.557 | 1.613 |
| V-ft | 1.103 | 1.319 | 1.454 | 1.533 |
| cf-V-ft | 1.076 | 1.313 | 1.451 | 1.518 |
| U-roll | 1.075 | 1.284 | 1.477 | 1.562 |
| IDM-veh | 0.989 | 1.021 | 1.079 | 1.089 |
| registered B5 | 1.066 | 1.236 | 1.442 | 1.539 |
| main model | 1.058 | 1.212 | 1.376 | 1.474 |

## 2. P_5 over events: simulated against measured

95% intervals from 1000 resamples of whole events (seed 0). The seed range is the Spearman of each single seed.

| Model | Events | Spearman (95%) | MAE (95%) | Spearman, single seeds |
| --- | --- | --- | --- | --- |
| V-ft | 21 | 0.936 (0.813 to 0.981) | 0.109 (0.084 to 0.134) | 0.922 to 0.940 |
| cf-V-ft | 21 | 0.945 (0.824 to 0.988) | 0.095 (0.069 to 0.125) | 0.936 to 0.947 |
| U-roll | 21 | 0.948 (0.830 to 0.992) | 0.094 (0.069 to 0.118) | 0.934 to 0.952 |
| IDM-veh | 21 | 0.803 (0.578 to 0.934) | 0.494 (0.425 to 0.548) | one seed |
| registered B5 | 21 | 0.945 (0.832 to 0.988) | 0.115 (0.091 to 0.139) | one seed |
| main model | 21 | 0.917 (0.756 to 0.980) | 0.157 (0.124 to 0.189) | 0.912 to 0.927 |

## 3. Events with P_5 > 1

| Model | Events | Measured > 1 | Simulated > 1 | Same side of 1 | > 1 in both |
| --- | --- | --- | --- | --- | --- |
| V-ft | 21 | 19 | 19 | 21 | 19 |
| cf-V-ft | 21 | 19 | 18 | 20 | 18 |
| U-roll | 21 | 19 | 19 | 21 | 19 |
| IDM-veh | 21 | 19 | 13 | 15 | 13 |
| registered B5 | 21 | 19 | 20 | 20 | 19 |
| main model | 21 | 19 | 20 | 20 | 19 |

## 4. Non-positive simulated gaps (gaps are not clipped)

| Model | Seed | Cars with gap ≤ 0 | By position | Events with such a car |
| --- | --- | --- | --- | --- |
| V-ft | 0 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| V-ft | 1 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| V-ft | 2 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| V-ft | 3 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| V-ft | 4 | 2 of 84 | 2:0 3:0 4:2 5:0 | 2 |
| cf-V-ft | 0 | 3 of 84 | 2:0 3:0 4:1 5:2 | 2 |
| cf-V-ft | 1 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| cf-V-ft | 2 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| cf-V-ft | 3 | 2 of 84 | 2:1 3:0 4:0 5:1 | 2 |
| cf-V-ft | 4 | 13 of 84 | 2:3 3:4 4:4 5:2 | 4 |
| U-roll | 0 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| U-roll | 1 | 1 of 84 | 2:0 3:0 4:0 5:1 | 1 |
| U-roll | 2 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| U-roll | 3 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| U-roll | 4 | 1 of 84 | 2:0 3:0 4:0 5:1 | 1 |
| IDM-veh | 0 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| registered B5 | 0 | 1 of 84 | 2:0 3:0 4:0 5:1 | 1 |
| main model | 0 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| main model | 1 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| main model | 2 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| main model | 3 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |
| main model | 4 | 0 of 84 | 2:0 3:0 4:0 5:0 | 0 |

Scores with every event removed in which any seed of that model has such a car (a 5-seed model has five chances to lose an event, a 1-seed model one; the sets of events differ between models):

| Model | Events left | Spearman (95%) | MAE (95%) | Measured > 1 | Simulated > 1 | Same side of 1 |
| --- | --- | --- | --- | --- | --- | --- |
| V-ft | 19 | 0.918 (0.754 to 0.975) | 0.114 (0.089 to 0.140) | 18 | 18 | 19 |
| cf-V-ft | 17 | 0.897 (0.654 to 0.983) | 0.111 (0.081 to 0.145) | 17 | 17 | 17 |
| U-roll | 20 | 0.940 (0.797 to 0.989) | 0.094 (0.069 to 0.118) | 19 | 19 | 20 |
| IDM-veh | 21 | 0.803 (0.578 to 0.934) | 0.494 (0.425 to 0.548) | 19 | 13 | 15 |
| registered B5 | 20 | 0.937 (0.796 to 0.983) | 0.113 (0.090 to 0.138) | 19 | 19 | 20 |
| main model | 21 | 0.917 (0.756 to 0.980) | 0.157 (0.124 to 0.189) | 19 | 20 | 20 |

Removed events: V-ft: 2019-07-04_platoon10_v2e003, 2019-07-04_platoon10_v2e005; cf-V-ft: 2019-07-04_platoon10_v2e001, 2019-07-04_platoon10_v2e003, 2019-07-04_platoon10_v2e004, 2019-07-04_platoon10_v2e005; U-roll: 2019-07-04_platoon10_v2e003; IDM-veh: none; registered B5: 2019-07-04_platoon10_v2e003; main model: none.

## 5. Reference: P_5 in pair mode (every car follows its recorded leader)

| Model | Events | Spearman (95%) | MAE (95%) | Simulated > 1 | Same side of 1 |
| --- | --- | --- | --- | --- | --- |
| V-ft | 21 | 0.957 (0.857 to 0.988) | 0.041 (0.024 to 0.064) | 19 | 21 |
| cf-V-ft | 21 | 0.962 (0.879 to 0.995) | 0.038 (0.020 to 0.061) | 19 | 21 |
| U-roll | 21 | 0.956 (0.869 to 0.984) | 0.053 (0.036 to 0.073) | 19 | 21 |
| IDM-veh | 21 | 0.986 (0.939 to 1.000) | 0.132 (0.112 to 0.152) | 17 | 19 |
| registered B5 | 21 | 0.953 (0.865 to 0.982) | 0.063 (0.045 to 0.084) | 18 | 20 |
| main model | 21 | 0.958 (0.878 to 0.986) | 0.060 (0.044 to 0.079) | 19 | 21 |

## 6. Pair mode with the recorded leader integrated by the chain's rule

The recorded leader's distance as Δt × `v_lead` instead of `x_lead`; D̂ against D on the 84 test pairs (5-seed models: mean D̂). Largest difference between the two leader distances over a replay: 0.75 m.

| Model | Spearman, `x_lead` | Spearman, integrated | MAE, `x_lead` | MAE, integrated | Largest change in D̂ (seed mean) | Largest change in D̂ (any seed) |
| --- | --- | --- | --- | --- | --- | --- |
| V-ft | 0.9289 | 0.9279 | 0.0266 | 0.0265 | 0.0092 | 0.0328 |
| cf-V-ft | 0.9278 | 0.9267 | 0.0292 | 0.0289 | 0.0065 | 0.0258 |
| U-roll | 0.8933 | 0.8921 | 0.0398 | 0.0395 | 0.0119 | 0.0281 |
| IDM-veh | 0.8145 | 0.8146 | 0.1113 | 0.1089 | 0.0067 | 0.0067 |
| registered B5 | 0.8695 | 0.8706 | 0.0435 | 0.0425 | 0.0257 | 0.0257 |
| main model | 0.8513 | 0.8488 | 0.0534 | 0.0519 | 0.0065 | 0.0068 |

## 7. Arithmetic check for B5 and the main model

Their chain replay keeps the float64 speed and gap of their stored pair-mode replay. With the float32 arithmetic of the other models instead:

| Model | Largest change in a chain D̂ | Largest change in P_5 | Spearman of P_5 (own) | Spearman of P_5 (float32) |
| --- | --- | --- | --- | --- |
| registered B5 | 0.00091 | 0.0011 | 0.9455 | 0.9455 |
| main model | 0.00077 | 0.00066 | 0.9169 | 0.9169 |

## Status of the models

V-ft, cf-V-ft, U-roll and IDM-veh are post hoc (`Extensions/`). Registered B5 and the main model are used here in a way their registration does not cover. 21 events from 4 runs, and recurring vehicles: the intervals describe resampling these events, not new runs.

One correction during the work: a first run advanced the recorded platoon leader (ahead of position 2) with `x_lead`, against the plan. It was found by comparing position 2 with the integrated-leader pair mode, fixed, and rerun before any result was reported. Between the two runs no median P_k moved by more than 0.008, no chain Spearman of a model's mean by more than 0.002, no chain MAE by more than 0.003, and no event count changed. Single seeds and cars moved more (a single-seed Spearman by up to 0.035, one car's D̂ by up to 0.16).

Files: `chain_cars.csv` (every car, model and seed), `event_P.csv`, `growth.csv`, `scores.csv`, `nonpositive.csv`, `excluded.csv`, `integrated_leader.csv`, `float32_check.csv`.
