# Deviation: start level of the predicted dip in the registered v4 run

Amended analysis (3). Checked against the code on 2 Dec 2026. No prereg or amendment file is changed.

## The rule

`Docs/prereg_amendment_3.md`, A9, operational reading 9:

> **D̂ (prereg 7.4, as specified for v3 in `Configs/baselines.toml`).** The simulated follower speed goes through the same R2 search with the same anchors: start window, t_fall, and the recorded search end of `events_v4.parquet` (column `foll_search_end`). D̂ = simulated depth ÷ the recorded `lead_depth` of `events_v4.parquet`.

`Configs/baselines.toml`, `dip_amended_3`, says the same: the simulated follower speed goes through rule R2 with the start level over `[window_start, t_fall)`.

So the start level is the mean of the **simulated** speed over the start window.

## What the registered v4 run did

It took the start level from the **recorded** speed:

- `Src/phantomjam/idm_replay.py`, `replay_event_pair`: `follower_start = float(event_row["foll_start"])`, and D̂ = (`follower_start` − lowest simulated speed from `t_fall` to `foll_search_end`) ÷ `lead_depth`. `foll_start` is the recorded start level in `events_v4.parquet`.
- `Src/phantomjam/idm_ar1_replay.py` (Baseline 4) does the same.
- `Src/phantomjam/mlp_replay.py` (registered Baseline 5 and the main model) calls `idm_replay.replay_event_pair`.

`Src/phantomjam/version_replay.py` follows the rule: the version's own measure function runs on the simulated speed. The v1 to v3 D̂ were made with it, and for v4 it was run as a diagnostic (`Results/baselines_scores/dhat_v4_simulated_start_check.csv`).

Baselines 1 and 2 involve no replay, so they are not affected.

## Both results

v4 pooled AstaZero test set, 84 pairs, 21 events. Spearman and MAE of D̂ against measured D, with 95% event-bootstrap intervals (`Configs/eval.toml`: 1000 resamples, seed 0, within vehicle × setting strata).

**The simulated start is primary**, because it is what the amendment says. The recorded start is what the registered run used and is reported alongside.

| Predictor | Spearman, simulated start (primary) | Spearman, recorded start | MAE, simulated | MAE, recorded | Largest change in a D̂ |
| --- | --- | --- | --- | --- | --- |
| B1 type only | 0.611 (0.531 to 0.674) | same (no replay) | 0.264 | same | none |
| B2 short gap | 0.443 (0.316 to 0.567) | same (no replay) | 0.208 | same | none |
| B3 IDM | 0.771 (0.667 to 0.842) | 0.697 (0.584 to 0.796) | 0.116 | 0.111 | 0.116 |
| B4 IDM + AR(1), mean of 20 seeds | 0.126 (−0.031 to 0.301) | 0.097 (−0.045 to 0.231) | 0.112 | 0.121 | 0.123 |
| B5 registered, seed 0 | 0.870 (0.807 to 0.916) | 0.863 (0.812 to 0.907) | 0.044 | 0.041 | 0.070 |
| Main model, early run (mean of 5 seeds) | 0.851 (0.768 to 0.910) | 0.832 (0.742 to 0.900) | 0.053 | 0.051 | 0.070 |

## Consequence

The Pass 1 verdict is **NOT PASSED under both start rules**. The main model's lower bound is above 0 in both, and its point estimate stays below registered Baseline 5 (0.851 against 0.870 with the simulated start, 0.832 against 0.863 with the recorded start). It stays above Baselines 1 to 4 in both.

## A second difference, which does not change D̂

`idm_replay.py` and `idm_ar1_replay.py` report "still falling at the boundary" from the slope of a straight line fitted to the last 5 s of the simulated speed. The dip rule's own test (A9 readings 5 and 9) is whether the end sample is strictly below every earlier sample of the search. D̂ is never truncated under either, so the scores above do not depend on it. The `still_falling` counts from those two files should not be read as the amendment's count.
