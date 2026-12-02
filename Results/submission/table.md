# Results: predicting the measured depth ratio D

Amended analysis (3), v4 labels, pooled AstaZero test set: **84 follower pairs in 21 events from 4 runs**. Spearman correlation and mean absolute error (MAE) of predicted D̂ against measured D, with 95% intervals from 1000 resamples of whole events (seed 0, within vehicle × setting strata).

**The registered Pass 1 verdict is NOT PASSED. Every Extensions row is post hoc: those models were built after the test set had been seen, and no row below changes the verdict.**

Two start rules for the predicted dip's start level (`Docs/deviation_start_level.md`): *recorded* = the recorded speed's start level (what the registered v4 run did); *simulated* = the simulated speed's start level (what amendment 3 says; primary). The Extensions replays use the simulated start only (`Extensions/Src/phantomjam/stage0/replay_np.py` and, for the single-fit cf MLP, `replay.py`: both pass the simulated speed to the dip rule from the first sample).

| Predictor | Status | Seeds | Spearman, recorded start | MAE, recorded start | Spearman, simulated start | MAE, simulated start |
| --- | --- | --- | --- | --- | --- | --- |
| B1 type only | registered baseline | no replay | 0.611 (0.531 to 0.674) | 0.264 (0.252 to 0.278) | 0.611 (0.531 to 0.674) | 0.264 (0.252 to 0.278) |
| B2 short gap | registered baseline | no replay | 0.443 (0.316 to 0.567) | 0.208 (0.188 to 0.231) | 0.443 (0.316 to 0.567) | 0.208 (0.188 to 0.231) |
| B3 IDM | registered baseline | 1 fit | 0.697 (0.584 to 0.796) | 0.111 (0.098 to 0.122) | 0.771 (0.667 to 0.842) | 0.116 (0.104 to 0.126) |
| B4 IDM + AR(1) | registered baseline | mean of D̂ over 20 noise seeds | 0.097 (−0.045 to 0.231) | 0.121 (0.105 to 0.137) | 0.126 (−0.031 to 0.301) | 0.112 (0.096 to 0.127) |
| B5 registered (unconstrained cf-stability MLP) | registered baseline | seed 0 | 0.863 (0.812 to 0.907) | 0.041 (0.035 to 0.047) | 0.869 (0.807 to 0.916) | 0.044 (0.039 to 0.048) |
| main model (early monotone run) | registered analysis | mean of D̂ over 5 seeds | 0.832 (0.742 to 0.900) | 0.051 (0.045 to 0.058) | 0.851 (0.768 to 0.910) | 0.053 (0.047 to 0.059) |
| U-roll | post hoc (Extensions) | mean of D̂ over 5 seeds | not available | not available | 0.893 (0.833 to 0.937) | 0.040 (0.034 to 0.044) |
| U-ft | post hoc (Extensions) | mean of D̂ over 5 seeds | not available | not available | not available | not available |
| V-ft | post hoc (Extensions) | mean of D̂ over 5 seeds | not available | not available | 0.929 (0.873 to 0.963) | 0.027 (0.022 to 0.031) |
| cf-V-ft | post hoc (Extensions) | mean of D̂ over 5 seeds | not available | not available | 0.928 (0.880 to 0.960) | 0.029 (0.025 to 0.034) |
| single-fit cf MLP | post hoc (Extensions) | 1 fit | not available | not available | not available; stored 0.879 | not available; stored 0.048 |
| IDM-type | post hoc (Extensions) | 1 fit | not available | not available | not available | not available |
| IDM-veh (per vehicle) | post hoc (Extensions) | 1 fit | not available | not available | not available | not available |

Not available: U-ft, single-fit cf MLP, IDM-type, IDM-veh (per vehicle). The single-fit cf MLP's per-pair predictions and weights are not part of this repository; its stored scores are quoted from `Extensions/audit/final_test_audit.json` and are not recomputed.

## Three different models called "cf"

- **Registered B5**: seed 0, `Results/models/baseline5_registered/`. Spearman 0.863 with the recorded start, 0.869 with the simulated start.
- **cf-MLP-jac**, the parent of cf-V-ft: 5-seed mean, Spearman 0.863 (simulated start). It is not registered B5, although the number matches B5's recorded-start value to three decimals. It has no row of its own above.
- **single-fit cf MLP**: one seed per controller type, a separate fit; Spearman 0.879 (stored). It is not B5 either.

## Paired event-bootstrap differences (simulated start)

Both predictors are scored on the same resampled events. Positive Spearman and negative MAE favour V-ft. All are post hoc comparisons.

| Difference | Spearman (95%) | MAE (95%) | Source |
| --- | --- | --- | --- |
| V-ft − B5 registered | +0.059 (+0.038 to +0.084) | −0.017 (−0.021 to −0.013) | computed here |
| V-ft − cf-V-ft | +0.001 (−0.017 to +0.016) | −0.003 (−0.005 to −0.000) | computed here |
| V-ft − single-fit cf MLP | +0.050 (+0.022 to +0.072) | −0.022 (−0.029 to −0.015) | stored, not recomputed: `Extensions/Results/stage6/paired_vs_cf_baseline.json` (1000 event resamples, seed 0) |

## Run-level swap p values

Stored in `Extensions/audit/final_test_audit.json` (`comparisons.<name>.run_swap.two_sided_p`), not recomputed. The unit is the run: all 16 swaps of the two models' labels within the 4 test runs, two-sided. The smallest possible value is 0.125. No such value is stored for V-ft against registered B5.

| Comparison | p, Spearman | p, MAE |
| --- | --- | --- |
| V-ft − single-fit cf MLP | 0.250 | 0.125 |
| V-ft − cf-V-ft | 0.875 | 0.500 |

## Baseline 4 has three recorded values

All are the mean of D̂ over 20 noise seeds on the same 84 pairs. None is chosen here.

| Spearman | MAE | Start rule | Noise draws and arithmetic | Where it is recorded |
| --- | --- | --- | --- | --- |
| 0.097 (−0.045 to 0.231) | 0.121 | recorded | registered B4 replay (one stream per noise seed and event row) | `Results/baselines_scores/pass1_v4_final.csv`, `dhat_v4_final.csv` |
| 0.126 (−0.031 to 0.301) | 0.112 | simulated | the same streams, through `version_replay` | `Results/baselines_scores/dhat_v4_simulated_start_check.csv`, `pass1_summary.json` |
| 0.069 (stored, not recomputed) | 0.118 | simulated | sota's replay: its own noise draws, innovation SD converted to a stationary SD, float32 | `Extensions/Results/stage0/idm_ar1_check.json` |

# Backup tables

## 1. Spearman within controller type (exploratory, not Pass 1)

Point estimates only; the groups are too small for useful intervals. B1 is constant within a type. Computed from the prediction files of the main table.

| Predictor | Start rule | ACC-max (8 pairs, 2 events) | ACC-min (60 pairs, 15 events) | human (16 pairs, 4 events) |
| --- | --- | --- | --- | --- |
| B1 type only | no replay | n/a | n/a | n/a |
| B2 short gap | no replay | 0.786 | −0.034 | 0.306 |
| B3 IDM | recorded | 0.857 | 0.539 | 0.976 |
| B3 IDM | simulated | −0.095 | 0.652 | 0.738 |
| B4 IDM + AR(1) | recorded | 0.643 | 0.281 | 0.747 |
| B4 IDM + AR(1) | simulated | −0.357 | 0.283 | 0.621 |
| B5 registered (unconstrained cf-stability MLP) | recorded | 0.952 | 0.780 | 0.953 |
| B5 registered (unconstrained cf-stability MLP) | simulated | 0.833 | 0.799 | 0.888 |
| main model (early monotone run) | recorded | 0.952 | 0.683 | 0.888 |
| main model (early monotone run) | simulated | 0.905 | 0.727 | 0.865 |
| U-roll | simulated | 0.857 | 0.810 | 0.903 |
| V-ft | simulated | 0.976 | 0.871 | 0.924 |
| cf-V-ft | simulated | 0.929 | 0.881 | 0.900 |
| single-fit cf MLP (stored) | simulated | 0.714 | 0.823 | 0.941 |

## 2. Closed-loop errors

### 2a. 60 s windows (exploratory)

From `Results/closed_loop/closed_loop_summary.csv`: non-overlapping 60 s windows of the test chunks, recorded leader, simulated from the recorded gap and speed. These are trajectory errors, so no dip start rule applies. Definition not agreed by the team (`Results/closed_loop/README.md`).

| Model | Seed rule | Gap RMSE (m) | Speed RMSE (m/s) | Share of windows with gap ≤ 0 |
| --- | --- | --- | --- | --- |
| B3 IDM | deterministic (noise off) | 7.05 | 0.604 | 0.000 |
| B4 IDM + AR(1), noise on | mean of per-seed metrics, seeds 0-19 | 27.72 | 1.665 | 0.000 |
| B5 registered (unconstrained cf-stability MLP, seed 0) | deterministic (seed 0) | 4.92 | 0.531 | 0.014 |
| main model early (noise off) | mean of per-seed metrics, seeds 0-4 | 5.48 | 0.521 | 0.000 |
| main model early (noise off) | seed 0 | 5.53 | 0.522 | 0.000 |
| main model early (noise off) | seed 1 | 5.38 | 0.518 | 0.000 |
| main model early (noise off) | seed 2 | 5.50 | 0.522 | 0.000 |
| main model early (noise off) | seed 3 | 5.43 | 0.521 | 0.000 |
| main model early (noise off) | seed 4 | 5.54 | 0.520 | 0.000 |

### 2b. Event replays of the Extensions models

Mean over the 84 test pairs of each replay's root-mean-square error from `window_start` to the end of the follower's search (5-seed models: mean over seeds). Replay with recorded leader and recorded initial state; these errors do not depend on a dip start rule (the D̂ of the same replays use the simulated start). **Not comparable with 2a**: different windows.

| Model | Source | Gap RMSE (m) | Speed RMSE (m/s) |
| --- | --- | --- | --- |
| U-roll | stored: `audit/final_test_audit.json` | 3.41 | 0.465 |
| U-ft | stored: `audit/final_test_audit.json` | 3.41 | 0.465 |
| V-ft | stored: `audit/final_test_audit.json` | 2.77 | 0.391 |
| cf-V-ft | stored: `audit/final_test_audit.json` | 4.72 | 0.425 |
| single-fit cf MLP | stored: `audit/final_test_audit.json` (1 fit) | 10.66 | 0.568 |

## 3. Non-positive gaps and gap error, seed by seed

Pairs (of 84) whose simulated gap reaches 0 or less at least once, and the mean gap RMSE. Event replays, simulated start. Compare one seed with one seed: the union over V-ft's five seeds is not comparable with the single cf fit and is not shown.

| Model | Fit | Pairs with gap ≤ 0 | Mean gap RMSE (m) |
| --- | --- | --- | --- |
| V-ft | seed 0 | 0 | 2.61 |
| V-ft | seed 1 | 1 | 2.99 |
| V-ft | seed 2 | 0 | 2.48 |
| V-ft | seed 3 | 0 | 2.77 |
| V-ft | seed 4 | 1 | 2.98 |
| single-fit cf MLP | its one fit (stored) | 16 | 10.66 |

## 4. Leave-one-run-out scores on the development pairs

Stored in `Extensions/audit/final_cv_audit.json`, not recomputed. Out-of-fold predictions for the train and validation pairs (150 pairs, 38 events), simulated start. Only the ACC-min folds hold out a whole run (128 pairs, 32 events); the human and ACC-max folds hold out events within a run. One test run (2019-07-04_platoon4) also supplies development events. These are not test scores.

| Model | Spearman, all | MAE, all | Gap RMSE (m) | Share of replays with gap ≤ 0, per seed | Spearman, ACC-min | MAE, ACC-min |
| --- | --- | --- | --- | --- | --- | --- |
| cf-V-ft | 0.890 | 0.043 | 2.58 | 0.008 | 0.898 | 0.041 |
| V-ft | 0.834 | 0.046 | 2.69 | 0.009 | 0.894 | 0.040 |
| cf-MLP-jac | 0.828 | 0.057 | 2.90 | 0.004 | 0.796 | 0.058 |
| U-roll | 0.735 | 0.063 | 3.15 | 0.009 | 0.782 | 0.059 |
| U-ft | 0.732 | 0.064 | 3.14 | 0.009 | 0.778 | 0.060 |
| U-ft-x4 | 0.730 | 0.064 | 3.14 | 0.009 | 0.777 | 0.060 |
| IDM-type | 0.720 | 0.116 | 3.53 | 0.000 | 0.684 | 0.120 |
| IDM-veh | 0.703 | 0.116 | 2.95 | 0.000 | 0.666 | 0.126 |

## 5. Pass 2, the noise audit (post hoc source: `Extensions/Results/learned/fixed_budget/`)

Stored result: `pass2 = true`, 95 of 95 runs; successful seeds 5/5 at 5% noise, 5/5 at 7%, 0/5 at 3.5%. Population: 54 ACC-min test pairs that grow. False-stability rate (FSR) = share of them read as stable (D̂ < 1.00). D̂ with the simulated start. Ranges are over the 5 seeds.

| Arm | Noise (%) | Seeds | FSR, selected | Pairs with gap ≤ 0 (of 84), selected | Signed D̂ bias, selected | FSR, epoch 100 | Pairs with gap ≤ 0, epoch 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| corrected | 2 | 5 | 0.00 to 0.00 | 0 to 0 | −0.066 to −0.060 | 0.00 to 0.00 | 0 to 0 |
| corrected | 3.5 | 5 | 0.17 to 0.24 | 0 to 0 | −0.112 to −0.109 | 0.17 to 0.19 | 0 to 0 |
| corrected | 5 | 5 | 0.96 to 0.98 | 35 to 36 | −0.233 to −0.225 | 0.52 to 0.65 | 0 to 0 |
| corrected | 7 | 5 | 0.96 to 0.98 | 35 to 36 | −0.234 to −0.226 | 0.70 to 0.87 | 0 to 0 |
| corrected | 10 | 5 | 0.96 to 0.98 | 34 to 36 | −0.234 to −0.226 | 0.78 to 0.83 | 0 to 0 |
| corrected | 15 | 5 | 0.96 to 0.98 | 33 to 36 | −0.237 to −0.229 | 0.70 to 0.80 | 0 to 0 |
| partial | 2 | 5 | 0.00 to 0.00 | 0 to 0 | −0.042 to −0.038 | 0.00 to 0.00 | 0 to 0 |
| partial | 3.5 | 5 | 0.02 to 0.02 | 0 to 0 | −0.070 to −0.066 | 0.02 to 0.02 | 0 to 0 |
| partial | 5 | 5 | 0.04 to 0.11 | 0 to 0 | −0.102 to −0.099 | 0.04 to 0.07 | 0 to 0 |
| partial | 7 | 5 | 0.35 to 0.35 | 0 to 0 | −0.123 to −0.123 | 0.33 to 0.35 | 0 to 0 |
| partial | 10 | 5 | 0.96 to 0.98 | 35 to 36 | −0.234 to −0.226 | 0.69 to 0.74 | 0 to 0 |
| partial | 15 | 5 | 0.96 to 0.98 | 34 to 36 | −0.234 to −0.226 | 0.44 to 0.46 | 0 to 0 |
| plain | 2 | 5 | 0.00 to 0.00 | 0 to 0 | −0.032 to −0.027 | 0.00 to 0.00 | 0 to 0 |
| plain | 3.5 | 5 | 0.00 to 0.02 | 0 to 0 | −0.029 to −0.024 | 0.00 to 0.02 | 0 to 0 |
| plain | 5 | 5 | 0.02 to 0.02 | 0 to 0 | −0.023 to −0.018 | 0.02 to 0.02 | 0 to 0 |
| plain | 7 | 5 | 0.02 to 0.02 | 0 to 0 | −0.014 to −0.005 | 0.02 to 0.02 | 0 to 0 |
| plain | 10 | 5 | 0.02 to 0.02 | 0 to 0 | 0.006 to 0.013 | 0.02 to 0.02 | 0 to 0 |
| plain | 15 | 5 | 0.00 to 0.02 | 0 to 0 | 0.048 to 0.055 | 0.00 to 0.02 | 0 to 0 |
| zero | 0 | 5 | 0.00 to 0.00 | 0 to 0 | −0.034 to −0.029 | 0.00 to 0.00 | 0 to 0 |

Four limits:

1. **The corrected arm's selected checkpoints are first-epoch ones.** The stored summary (`Extensions/Results/learned/summary.md`) names first-epoch validation selection as a limit. The per-run files here do not record the selected epoch, so this is not re-verified run by run. (`audit/target_correction_audit.md` reports epoch 1 for every corrected ACC-min checkpoint of a later, separate set of runs.)
2. At 5% noise the corrected arm's selected checkpoints give a gap ≤ 0 in 35 to 36 of 84 replays per seed, so a low D̂ there comes with many unphysical trajectories.
3. The 100-epoch fixed budget was added after an early-stopped pilot (`Extensions/Results/learned/PROVENANCE.md`).
4. It is not recomputed here: the run folders (weights, histories, per-pair predictions) are missing, and only the per-run aggregates are stored.

## 6. R4 and R5 (**exploratory**; definitions not agreed by the team)

From `Results/exploratory/`. R5 and the D part of R4 use **measured** D over all splits, so no replay and no start rule.

| Pair set | Quantity | Estimate (95%) | Pairs | Events |
| --- | --- | --- | --- | --- |
| scored_with_D (primary reading) | median D, human | 0.977 (0.931 to 0.998) | 26 | 7 |
| scored_with_D (primary reading) | median D, ACC-min | 1.134 (1.122 to 1.153) | 188 | 47 |
| scored_with_D (primary reading) | median D, ACC-max | 1.048 (0.991 to 1.100) | 20 | 5 |
| scored_with_D (primary reading) | median D difference, human minus ACC-min | −0.157 (−0.203 to −0.131) | 214 | 54 |
| scored_with_D (primary reading) | median D difference, human minus ACC-max | −0.071 (−0.140 to −0.006) | 46 | 12 |
| labelled_1.05 (sensitivity) | median D, human | 0.946 (0.946 to 0.946) | 17 | 7 |
| labelled_1.05 (sensitivity) | median D, ACC-min | 1.157 (1.147 to 1.166) | 155 | 46 |
| labelled_1.05 (sensitivity) | median D, ACC-max | 1.100 (1.100 to 1.100) | 13 | 5 |
| labelled_1.05 (sensitivity) | median D difference, human minus ACC-min | −0.211 (−0.220 to −0.201) | 172 | 53 |
| labelled_1.05 (sensitivity) | median D difference, human minus ACC-max | −0.154 (−0.154 to −0.154) | 30 | 12 |
| scored_with_D (primary reading) | median D difference, ACC-min minus ACC-max | 0.086 (0.031 to 0.153) | 208 | 52 |
| labelled_1.05 (sensitivity) | median D difference, ACC-min minus ACC-max | 0.057 (0.047 to 0.067) | 168 | 51 |

R4 margin ordering (model readout, no start rule): speed-bin × seed cases with m(ACC-min) < m(ACC-max).

| Model | Cases |
| --- | --- |
| main model early (seeds 0-4) | 30 of 30 |
| B5 registered (seed 0), READOUT ONLY | 3 of 5 |

## Checks run while building this file

32 checks (recomputed against stored values, tolerance 0.001): 32 passed, 0 failed.
