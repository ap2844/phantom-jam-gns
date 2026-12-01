# Pre-registration amendment 3

**Written on 24 Nov 2026**, after the v3 event labels under `Docs/prereg_amendment_2.md` (commit 8c0e52e) were seen on AstaZero, and before any model or baseline prediction: no D̂ exists for any pair. **No event, D or label exists on the new datasets of A10:** their audits (`Docs/data_audit_<name>.md`, commit 71549ec) used raw speeds and gaps, the platoon leader's slowdowns, and synthetic checks only. v1 (registered, `Docs/prereg.md`, commit 52e0b57), v2 (amendment 1, commit f9df785) and v3 (amendment 2, commit 8c0e52e) **stay reported** as they were registered. Nothing here changes them or their outputs in `Results/events/`, `Results/events_v2/` and `Results/events_v3/`. All three must rebuild byte for byte.

`Docs/prereg.md` and amendments 1 and 2 are not edited. Everything they fix that this amendment does not name stays as they fix it. The commit that adds this file alone (message "prereg amendment 3") is the amendment's time stamp. v4 outputs go to `Results/events_v4/` and are labelled "amended analysis (3)" everywhere ("amended (3)" in the deck).

What had been seen: the v3 labels on AstaZero and the other openACC campaigns, and `Results/events_v3/deviations.md`, W1. The 0.5 m/s rise of A5 sometimes ends a follower's search at a wobble before its lowest point. 13 human, 2 ACC-max and 10 ACC-min pairs are flagged. Without them the pooled test set (60 grow, 5 die) no longer meets the small-type rule. A9 is chosen on synthetic data by a rule fixed before the check was run (`Checks/c9_dip_rule.py`, commit 46fe1dd), not on any D or label. A10's rules rest on raw-data facts and synthetic checks.

## A9. Dip rule: the lowest speed over the capped search (R2)

Each follower's dip is its **lowest speed over the whole capped search**, from the leader's fall start t_fall to the cap t_arr′ + 60 s. There is no stop test. Everything else in amendment 2, A5, stays: start levels, t_arr′, the cap, the platoon leader's depth, D from each car's own measurement, and truncation.

**Justification: `Checks/c9_dip_rule.py`, result table `Results/events_v4/c9_dip_rule.md`.** The check simulates 5-car platoons at 0.1 s. Followers use IDM with a response lag (ACC-like 0.5 to 3 s, human-like 1 to 4 s), AR(1) acceleration noise, pre-event oscillation in 30% of runs, and speed noise of 2 cm/s, 5 cm/s, or 0.1 to 0.3 m/s. Leaders make recovering dips or held slowdowns (hold 60 to 300 s) of 2 to 8 m/s; 800 runs per follower kind. Each rule is applied through the event code itself. True D comes from the noise-free run and each car's full response. The choice rule was fixed in the script before the full run: lowest 95th-percentile |D_est − D_true|, worst of the two follower kinds; a tie (within 0.01) goes to the simplest rule.

| Rule | 95th pct error, ACC-like | 95th pct error, human-like | Score | Label disagreement at 1.05 (ACC / human) |
| --- | --- | --- | --- | --- |
| R0, v3: stop at the first 0.5 m/s rise (reference) | 1.054 | 1.327 | 1.327 | 28.9% / 40.3% |
| R1: 0.5 m/s rise held for 5 s | 0.329 | 0.855 | 0.855 | 17.6% / 27.7% |
| **R2: lowest speed over the capped search** | **0.234** | **0.442** | **0.442** | **15.5% / 21.9%** |
| R3: lowest speed until back within 1 m/s of the start level | 1.284 | 2.538 | 2.538 | 25.9% / 34.6% |

R2 has the lowest error in every breakdown: noise class, recovering or held leader, pre-event oscillation, and follower position. W1 (`Results/events_v3/deviations.md`) is the reason a new rule was needed. One c9 revision was made before the full run, on collision and realism grounds; it is recorded in the script. A 15-run smoke test with a pure IDM dead time collided in 53 of 68 human-like draws and gave true D up to 5. The follower law was changed to a response lag. The smoke test had printed its rule table (R2 lowest), and the choice rule was not changed.

**Operational reading, fixed here before any v4 output exists:**
1. A9 applies to every event that amendment 1 analyses (same event ids, windows, merging, exclusions and split; A5 reading 1), on AstaZero, on the four other openACC campaigns that pass A2, and on the new datasets of A10.
2. The platoon leader's start level, depth and t_arr′ are those of A5 reading 2. Each follower's start level is its mean over [t_fall − 5 s, t_fall), as in A1.
3. **Search span.** Each follower is searched from t_fall to the first of these:
   - the cap t_arr′ + 60 s;
   - the last sample before its speed goes missing, or before the 0.1 s grid breaks (A5 reading 5);
   - **the last sample before the next leader slowdown's fall start.** This is the first slowdown that the event code detects (prereg 3.2) on the same leader stretch with t_fall after this event's window end, of any status. This boundary is new.

   Its reason is leader timing only. After a recovering dip, the leader can start a new slowdown within 60 s of t_arr′ without the two being merged. A capped minimum would then take the follower's response to the next slowdown as its dip for this one. c9 had one slowdown per run and could not test this. The number of searches ended by each boundary is reported.
4. **The dip** is the lowest speed over the search span. Depth = start level − dip. D = follower depth ÷ direct-leader depth, with the direct leader measured the same way (A5 reading 4).
5. **Still falling** (A5 reading 5, unchanged in form): the end sample is strictly below every earlier sample of [t_fall, end]. Such a follower gets no D (`follower_truncated`), and the pair behind it gets `direct_leader_truncated`. Counted per type, with the end reason (cap, data or next slowdown).
6. **Flags and side measures** (A5 reading 6, applied to R2). "Low point in the last 5 s": the lowest speed falls in the last 5 s before the end of the search. Under R2 this flags dips still deepening near the cap, and it is reported as prereg 4.3's sensitivity. "Not recovered": the car is not back within 1 m/s of its start level at the last sample of its search. Makridis Eq. 6 and Ciuffo L∞ are taken over [t_fall, end of search].
7. **Floors.** AstaZero and the other openACC campaigns keep A6 (0.75 m/s). The new datasets use their own floors (A10).
8. **Labels.** Thresholds 1.05, 1.02 and 1.00, the dead band, the not-scored rule (pre-fall speed below 2 m/s), the controller-change rule, scoring units (prereg 4.6) and the small-type rule are unchanged.
9. **D̂ (prereg 7.4, as specified for v3 in `Configs/baselines.toml`).** The simulated follower speed goes through the same R2 search with the same anchors: start window, t_fall, and the recorded search end of `events_v4.parquet` (column `foll_search_end`). D̂ = simulated depth ÷ the recorded `lead_depth` of `events_v4.parquet`. A simulated speed still falling at the end keeps its lowest speed. Predictions are never truncated, and the cases are counted. This settles the D̂ point that `HANDOFF.md` left open for v3.
10. **W1 check, redone.** For every pair, how far the follower and its direct leader go below their v4 dip between the end of their search and the cap (data permitting). Pairs where either goes more than 0.5 m/s lower are flagged. Under R2 a flag can arise only from a search ended by missing data or by the next slowdown.

## A10. New datasets

Audited in `Docs/data_audit_<name>.md`. Sources, conversion and layout facts are in `Configs/datasets.toml`; quality settings are in `Configs/campaigns_external.toml`; the floor check is in `Results/events_v4/floor_check.md` (all commit 71549ec).

| Dataset | Included | Rate | Gap | Noise (m/s) | Floor (m/s) | Controller types |
| --- | --- | --- | --- | --- | --- | --- |
| `uga_ev`: UGA EV platoon (GA-72, 2025) | **yes** | 10 Hz | GPS positions | 0.038 | **1.5** | ACC-max (exp. 1 to 4), ACC-min (exp. 6, 8), human (exp. 9 to 12) |
| `cats_acc`: CATS ACC (test0501, test1118, test1124) | **yes** | 10 Hz and 1 Hz | GPS positions | 0.045 (10 Hz), 0.023 (1 Hz) | **1.5** | ACC-unknown (test1118/1124 veh 2, 3), human (veh 4, 5), ACC-min/mid/max (test0501 headways 1 / 2, 3 / 4) |
| `cats_platoon`: CATS AV platooning | **no** | 1 Hz | GPS positions | 0.044 | 3.0 | – |
| `carma1`: CARMA1 CACC/ACC platoon (Aberdeen, 2016) | **yes** | 20 Hz, taken at 10 Hz | follower radar | 0.023 | **0.75** | ACC-min (scenarios 1.4, 2.4), **CACC** (3.3, 3.4) |

**Exclusion of `cats_platoon`:** at its measured noise and 1 Hz rate, only a leader dip of 3.0 m/s or more keeps D within 1 ± 0.05. Only 4 of its 9 leader slowdowns that pass event rule v2 are that deep, fewer than the 5 fixed in `Checks/c8_dip_floor.py`. Moreover, none of those 9 lies in a sheet with a direct pair: tests 1 to 20 never fall 2 m/s within 10 s, and sheets 201 to 203 lack the middle car.

**Operational reading, fixed here:**
1. **Conversion** exactly as `phantomjam.load_external` with `Configs/datasets.toml` at commit 71549ec:
   - every run goes onto a 0.1 s grid;
   - 1 Hz files are linearly interpolated between consecutive samples 1 s apart only;
   - GPS gaps are the signed antenna distance minus the leader's length;
   - CARMA1 gaps are the follower's radar range, with range 0 read as missing and gaps of at most 0.3 s interpolated; its speeds are those the Volpe report uses (`speed_CACC`; PinPoint speed for WHITE in ACC and Hybrid runs);
   - UGA experiments 5 and 7, and the fourth vehicle in 11 and 12, are excluded (authors' exclusions as given; the paper text was not reached).
2. **Data quality: A2 unchanged.** A campaign needs a gap or a computable gap, per-car speed and at least one follower. Per-pair r ≥ 0.99 of the gap rate against Δv on the converted file; a file with a pair at r < 0 is excluded whole. Passing pairs: UGA 19 of 28, CATS ACC 54 of 65, CARMA1 10 of 55 (4 files excluded).
3. **Pair table: the AstaZero rules** (`Configs/data.toml`) with one change. The consistency tolerance is the same multiple of each sensor's typical gap-rate error as on AstaZero: 0.2 m/s × (median gap-check RMSE of the dataset's passing pairs ÷ AstaZero's 0.0204 m/s), never below 0.2. That gives UGA 0.88, CATS ACC 0.65 and CARMA1 1.32 m/s (`consistency_threshold` in `Configs/campaigns_external.toml`). **Reason:** at 0.2 m/s the scattered drops cut UGA's series into fragments under 60 s (34% of rows kept) and kept 1% of CARMA1's. AstaZero and the openACC campaigns keep 0.2 m/s.
4. **Events, windows and exclusions:** amendment 1, A1, unchanged, on each run's platoon leader. Dips under A9 with the dataset's floor (column "Floor" above) in place of A6's 0.75 m/s.
5. **Controller types** come from the dataset documentation, per file and position, as in the table above. CACC is its own type (family `CACC`) and is **never pooled with ACC** in any count, score or small-type test. ACC-unknown is ACC with an unknown setting. A setting is a stratum within a type, as for openACC.
6. **Split per dataset, fixed now: the last 30% of each run is test, with a 60 s buffer.** This is prereg section 5's time-block rule applied to every run (file): cut at 70% of the run's pair-table time span; an event whose A1 window ends at least 60 s before the cut is training; one whose window starts at or after the cut is test; any other is excluded (`split_boundary`). There is no validation set. **Why the default:** every run of these datasets is a self-contained repetition of one protocol, so a within-run time block works for each.

   **Stated cost:** UGA's leader follows the same scripted profile in every experiment (high-speed oscillations, transition, low-speed oscillations, stop). Its test portion is therefore mostly the low-speed part, and the speed regimes of train and test differ. This is accepted rather than splitting by experiment: with 10 experiments across three types, holding out whole experiments would leave single runs per type. Models for Pass 1 are trained on AstaZero only (prereg 1.3). The new datasets' training portions may be used only in analyses labelled exploratory.
7. Mixed-type events (CATS test1118 and test1124: ACC and human followers in one platoon) are split into one scoring unit per type (prereg 4.6). Bootstrap strata are vehicle × setting (`Configs/eval.toml`).

## A11. Role of the new datasets

Pass 1 stays **judged on the pooled AstaZero test set only (A7 unchanged)**, scored with A3 (Spearman of D̂ against D, MAE; AUROC and balanced accuracy where the set meets the small-type rule). Under this amendment the primary target is the **v4 D (amended analysis (3))**. v3 (amended (2)), v2 (amended) and the registered v1 are reported alongside. Pass 2 is unchanged (prereg 7.2, AstaZero ACC-min only). Its amended (3) population, the AstaZero ACC-min test pairs labelled grows under v4, is reported next to v1 to v3.

The new datasets are a **secondary analysis** and never decide a pass. For each dataset and controller type (CACC separate), the report gives:
- counts of events, pairs and labels at 1.05, 1.02 and 1.00, for all pairs and for test pairs;
- the D distribution;
- the small-type rule;
- AUROC and balanced accuracy of D̂ against the labels, with their event-resampled intervals, wherever the set meets the small-type rule. The set is the dataset's test split, with all pairs reported alongside.

They are never pooled with AstaZero for any verdict. The other openACC campaigns keep their role under amendment 1 (A2 reading 3: every event test, reported on its own).

## A12. Freeze

After this amendment, **no further amendment changes the event, window, dip, floor or label rules**, nor A10's conversion, quality and split rules. Anything that later turns out not to work as intended is a reported deviation in `Results/events_v4/deviations.md`, with its consequence. v4 is the last version of the labels.
