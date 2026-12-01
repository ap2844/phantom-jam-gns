# Pre-registration

**Agreed by Anirudh on behalf of Group 7 on 24 Nov 2026; teammates informed. Any later change is a reported deviation.**

This document fixes, before any result exists, which data are used, how events, dips, depth ratios D and labels are defined, how models are scored and what counts as a pass. The commit that adds this file (message "pre-registration") is its time stamp. When it was committed, no event, dip, D or label had been computed on any openACC campaign. The data audits (`Docs/data_audit.md` and `Docs/data_audit_<campaign>.md`) were finished before it; they contain no events.

Reasons for every choice, with the numbers behind them: `Docs/prereg_rationale.md`, including its Decisions log. The thresholds are also in `Configs/events.toml`, `Configs/baselines.toml`, `Configs/eval.toml`, `Configs/stats.toml`, `Configs/campaigns.toml` and `Configs/splits/by_run_time_blocks.toml`. If a config and this document disagree, this document holds and the difference is a deviation.

A rule that cannot be applied as written is not changed. It is recorded with its consequence in `Results/events/deviations.md`, and the rest of the analysis continues.

Conventions: Δv = v_leader − v; Δt = 0.1 s; positions count from the platoon leader (car 1); a pair is a follower at position p and its direct leader at p − 1.

## 1. Campaigns and data quality

### 1.1 Exclusion rules, applied now

A campaign is excluded if any of these holds (`Configs/campaigns.toml`, `[exclusion_rules]`; computed by `phantomjam.audit_campaign` on the raw files, before any cleaning rule):

1. it has no gap (IVS) column;
2. it has no per-car speed (no file has the speeds of both cars of a pair);
3. it has fewer than three followers, counted as direct pairs (Speed(p−1), Speed(p), IVS(p−1)) in its best file;
4. its gap change correlates with the speed difference below 0.99: the pooled Pearson r, over every pair and file, of the 11-sample Savitzky–Golay derivative of the gap against v_leader − v, on samples with follower speed above 1 m/s.

### 1.2 Result

All seven campaign folders of the openACC database (JRC FTP, `TransportExpData/JRCDBT0001/LATEST/`) were listed. All are under 500 MB, so all were downloaded and audited; none was skipped for size.

| Campaign | Followers (best file) | Gap column | Per-car speed | Pooled r | Verdict |
| --- | --- | --- | --- | --- | --- |
| AstaZero | 4 | yes | yes | 0.9998 | **passes** |
| ZalaZONE | 10 | yes | yes | 0.9403 | excluded: r < 0.99 |
| Vicolungo | 4 | yes | yes | 0.3565 | excluded: r < 0.99 |
| JRC low speed | 2 | yes | yes | 0.9877 | excluded: fewer than three followers; r < 0.99 |
| Cherasco | 2 | yes | yes | 0.6225 | excluded: fewer than three followers; r < 0.99 |
| Casale | 1 | yes | yes | 0.9992 | excluded: fewer than three followers |
| One vehicle, multiple drivers | 0 | no | no | – | excluded: no gap column; no per-car speed; no followers |

**Only AstaZero passes.** Details: `Docs/data_audit_<campaign>.md` section 8 (AstaZero: `Docs/data_audit.md` section 9).

### 1.3 How passing campaigns are analysed

- Every passing campaign is analysed under the same rules, and its findings are reported on their own.
- AstaZero keeps the split decided below (section 5). Each other passing campaign is scored as a held-out test set in full, with models trained on AstaZero only. A pooled analysis over campaigns is secondary and never decides a pass.
- No campaign is dropped after events or labels exist. Adding a campaign after this commit (for example a corrected re-release of an excluded one) is a reported deviation.
- Noise-audit claims (Pass 2) use AstaZero only, because the other campaigns are published interpolated or smoothed.

With only AstaZero passing, the other-campaign rules in this document (sections 1.3, 2.6 and 4.6) have nothing to act on. They stay in force as written.

## 2. Data and pair tables

### 2.1 Pair table (decided 21 Nov 2026)

- AstaZero: `Data/processed/astazero/pairs.parquet`, built by `phantomjam.load_openacc` with `Configs/data.toml`; 539,147 rows in 867 chunks. One row per follower per 0.1 s.
- Gap kept in [0.5, 120] m. Samples with |ṡ − Δv| > 0.2 m/s are dropped (absolute reading), with ṡ from the 11-sample Savitzky–Golay filter (order 2). Acceleration a is the same filter's derivative of v. Contiguous kept segments shorter than 60 s are dropped; the rest are cut into 60 s chunks, with the tail merged into the previous chunk.
- Other campaigns: `phantomjam.load_campaign` with the same rules. Samples with a missing speed or gap are dropped first, and a time step other than 0.1 s breaks the series.

### 2.2 Speed bins and margin curves

Speed bins are 2 m/s wide. Margin curves exclude bins with fewer than 600 rows (60 s) for that controller type, and say so wherever they are shown: human 2–12 m/s; ACC-min 34–36; ACC-max 0–14 (`Docs/data_audit.md` §8.2).

### 2.3 Noise reference

Training-noise levels η are percentages of the **ACC-min within-chunk speed SD, 3.77 m/s**. The grid:

| η (% of SD) | 0 | 2 | 3.5 | 5 | 7 | 10 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| m/s | 0 | 0.075 | 0.132 | 0.188 | 0.264 | 0.377 | 0.565 |

### 2.4 Near-equilibrium

A pair row is near equilibrium if v ≥ 2 m/s, |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s in a row within one chunk. That is 38% of AstaZero pair rows (human 27%, ACC-min 39%, ACC-max 57%).

### 2.5 Controller types

- AstaZero: per follower, from its Driver column and the file's Distance_setting (human, ACC-min, ACC-max). **ACC-min on 4 Jul and 5 Jul is one type**; the breakdown by day is descriptive and does not count toward pass or fail.
- Other campaigns: per sample, from the follower's Driver column where it exists, otherwise from the file's ACC flag (1 ACC, 0 human, 2 or blank unknown). Settings map to min (shortest), max (longest) and mid (in between) as in `Configs/campaigns.toml`.

### 2.6 Pairs whose controller changes

A pair whose follower's controller type changes inside the event window gets no D and no label, and is counted. (This cannot happen in AstaZero, whose Driver columns are constant within each file.)

## 3. Events

### 3.1 Event rule (Option A)

An event is a slowdown of the platoon leader (car 1) that falls by **at least 2 m/s within 10 s** and returns to **within 1 m/s of its starting level within 60 s**. The starting level is the leader's mean speed over the **5 s before the fall**. Every threshold is on the leader alone.

### 3.2 Detection, step by step

1. Events are found on the leader's recorded speed over the whole file. Where a file's leader series has breaks (a time step other than 0.1 s or missing values), detection runs on each unbroken stretch.
2. At sample k, the start level L(k) is the leader's mean speed over the 5 s before k.
3. The fall starts at t_fall, the first k at which the leader's speed somewhere in the next 10 s reaches L(k) − 2 m/s. The first sample at which it does is t_hit. The event's start level is L(t_fall).
4. The leader recovers at t_rec, the first sample after t_hit at which its speed is back to at least L − 1 m/s. If t_rec − t_hit ≤ 60 s the slowdown is a **recovering event**. Otherwise it is **non-recovering**: it is counted and reported, but not analysed.
5. The search resumes at t_rec (at t_hit + 60 s after a non-recovering slowdown).

### 3.3 Window and merging

- An event's window runs from t_fall − 5 s to t_rec + 20 s.
- Recovering events whose windows overlap become one event (merged by the leader's windows only, no length cap). A merged event keeps the first event's t_fall and start levels and the last one's t_rec. The number of merged events and the longest merged window are reported.

### 3.4 Event exclusions (each counted)

1. **Truncated:** the window runs past the start or end of the file or stretch.
2. **Needs a dropped sample:** the window contains a sample missing from the pair table for any pair of the platoon.
3. **Split boundary:** in a time-block run (AstaZero platoon4), the window crosses the cut or touches the 60 s buffer (section 5).

Non-recovering slowdowns are counted separately (3.2, step 4).

## 4. Dips, depth ratio and labels

### 4.1 Dip of each car

Measured in windows anchored on the leader's fall, the same for every car:
- **start level:** the car's mean speed over [t_fall − 5 s, t_fall);
- **dip window:** [t_fall, t_rec + 20 s];
- **depth:** start level minus the car's lowest speed in the dip window. Only the dip counts; overshoots above the start level do not.

### 4.2 Depth ratio and labels

- For each pair, **D = follower depth ÷ direct-leader depth** (Ciuffo's strict ratio).
- **Primary label, threshold 1.05:** *grows* if D > 1.05, *dies* if D < 0.95. Pairs with 0.95 ≤ D ≤ 1.05 are the dead band; they are excluded and counted.
- Every verdict is also reported at **1.02** (grows > 1.02, dies < 0.98) and **1.00** (grows > 1, dies < 1).
- A pair whose **direct leader dipped by less than 1 m/s** gets no D and no label; the number is reported per position. (The platoon leader always dips by at least 2 m/s, so the position-2 pair is never affected.)

### 4.3 Non-recovering follower dips

The pair is kept, and its depth is the lowest speed in the window. Two numbers are reported: pairs whose follower is not back within 1 m/s of its start level by the end of the window, and pairs whose follower minimum falls in the last 5 s of the window. Results are also reported with these pairs excluded.

### 4.4 Measures reported alongside (not labels)

- **Makridis Eq. 6:** per car, the platoon leader's highest speed in the 5 s pre-fall window minus that car's lowest speed in the dip window. A pair grows by this measure if the follower's value is above its direct leader's.
- **Ciuffo L∞:** per car, the largest absolute deviation of its speed from its own start level in the dip window; per pair, follower ÷ direct leader.

### 4.5 Pairs that are not scored

Pairs whose follower's mean speed over the pre-fall window is below 2 m/s are left out of scoring for every predictor (baseline 2 has no score there), and counted.

### 4.6 Mixed-type events

`score()` requires one controller type per event. Where an event's pairs differ in controller type (possible in other campaigns, not in AstaZero), the event is split into one scoring unit per type, and the split is reported.

## 5. Split and assignment of events

- **Primary split: `by_run_time_blocks`.** Test: platoon10 (human), platoon9 and 050719_platoon1 (ACC-min), and the last 30% of platoon4 (ACC-max). Validation: platoon8. Training: the rest. In platoon4 the cut is at 70% of the run's pair-table time span. Training material must end at least 60 s before the cut; test material starts at or after it.
- **Events are assigned by their whole window.** In held-out runs, an event takes its run's split. In platoon4, an event whose window ends at least 60 s before the cut is training; one whose window starts at or after the cut is test; any other event is excluded (section 3.4, item 3).
- **Leave-one-vehicle-out (`lovo`)** is reported separately: a pair belongs to the fold of its follower vehicle. The BMW fold is also the position-3 fold.
- Other passing campaigns: every event is test (section 1.3).

## 6. Scoring

`phantomjam.evaluate.score()`: AUROC and balanced accuracy of D̂ against the labels, overall and within each controller type. 95% percentile intervals from 1000 resamples of whole events, resampled within vehicle × setting strata (`Configs/eval.toml`). The balanced-accuracy threshold is D̂ = 1.

## 7. Pass rules

### 7.1 Pass 1 (prediction)

The noise-free model's D̂ reaches **AUROC ≥ 0.75 (or balanced accuracy ≥ 0.70)** and **beats every baseline**, overall and within each controller type judged under section 8. Primary label and the primary split's test set.

"Beats" means that the model's point estimate is higher than each baseline's on the metric through which the bar was met (AUROC, or balanced accuracy if Pass 1 is met through it). Bootstrap intervals of the differences are reported but are not part of the rule.

### 7.2 Pass 2 (noise audit, AstaZero only)

With GNS training noise, **more than half of growing pairs read "stable"** at some noise level between **3% and 7% of the speed SD** (grid levels 3.5, 5 and 7%). Plain noise (without the GNS target correction) stays **under 20% at 10%**. Both must hold in **at least 3 of 5 training seeds** (seeds 0 to 4).

- The population is the AstaZero ACC-min test pairs labelled *grows* (primary label).
- A pair reads "stable" if its D̂ < 1.00 under the trained model's drift (protocol of section 7.4).
- The margin-sign reading (m > 0 at the pair's pre-fall speed) is reported alongside and does not count.

### 7.3 Baselines

Every fitted baseline uses the training split only. Full settings are in `Configs/baselines.toml`.

1. **Controller type only.** p = share of labelled training pairs of that type that grow; D̂ = 0.5 + p. Within one type its AUROC is 0.5 by construction. A type with no training pairs uses the pooled share.
2. **Short-gap rule.** Score = −h, with h the mean of gap ÷ follower speed over the 5 s before the leader's fall. The direction is fixed in advance: short headway means grows. For balanced accuracy, the cut h* maximises balanced accuracy on labelled training pairs (ties: the middle of the tied range), and D̂ = h*/h. It is never refit on validation or test data.
3. **Calibrated IDM.** One fit per controller type. Rollout fit: each training chunk is simulated with the recorded leader, minimising the speed RMSE. `scipy.optimize.differential_evolution`, seed 0, default settings. δ = 4. Bounds: v0 15 to 45 m/s; T 0.5 to 4 s; s0 0.5 to 8 m; a 0.1 to 4 m/s²; b 0.1 to 5 m/s². Any fitted parameter at a bound is reported.
4. **IDM with AR(1) noise, replaying the recorded leader.** AR(1) σ and ρ fitted by the Kalman likelihood, with speed observation noise fixed at 0.02 m/s, on the acceleration the baseline 3 IDM does not explain. One fit per controller type; 20 noise seeds (0 to 19).
5. **cf-stability MLP**, release v2.2.0 (Zenodo 10.5281/zenodo.23520296; git tag v2.2.0), with its published settings: 3 → 64 → 64 → 1, tanh; lr 1e-3, batch 4096, up to 100 epochs of 300 steps, patience 10; one-step acceleration MSE plus a rollout loss (weight 1, 50 steps, 256 segments); warm-up 30 samples, gradient clip 10, float32, seed 0; no stability penalty. Optimiser Adam, weight decay 0 (`train.yaml` does not name it; Gorodnichev and Moseva 2026, section 4.3, does). Changes our data forces:
   - the dv sign is flipped on the way in (the release uses v − v_lead);
   - our pair-table chunks are the data source, with the pair-table acceleration as the target;
   - our split replaces the release's folds;
   - **one MLP per controller type**, with no type input, as the release's separate views do;
   - **early stopping:** ACC-min on platoon8; human and ACC-max each on the last 15% in time of their own training data, with a 60 s buffer before it, both taken out of training and never scored (reason: platoon8 holds only ACC-min);
   - package versions differ from the release's pins.
   Any further change is recorded and justified in the config before training, never after a score is seen.

### 7.4 D̂ for model-based predictors (baselines 3, 4 and 5 and our model)

Pair mode: each follower is simulated alone against its recorded direct leader (speed and position from the pair table). The simulation starts from the recorded gap and speed at the window start (t_fall − 5 s) and runs at Δt = 0.1 s with semi-implicit Euler (v first, then x with the new v). Any warm-up history comes from the recorded samples before the window start. Simulated speed is clipped at 0, and non-positive simulated gaps are counted and reported. The simulated follower speed goes through exactly the window and depth rules of section 4.1. **D̂ = simulated follower depth ÷ recorded direct-leader depth.** D̂ is deterministic for baselines 3 and 5 and for our model's drift (noise off). For baseline 4 it is the mean of D over noise seeds 0 to 19.

## 8. Small controller types

- Within-type Pass 1 is judged for a type only if its test set has **at least 10 growing and 10 dying labelled pairs, each class coming from at least 5 different events**. Dead-band, unlabelled and unscored pairs are not counted.
- Other types are reported with counts and intervals and do not count toward pass or fail.
- **Overall AUROC is always judged.**
- A judged type with **fewer than 20 pairs of either class** is flagged "wide interval" next to its verdict, with its bootstrap interval. The flag does not change pass or fail.

## 9. What is reported from event extraction

For each passing campaign, in `Results/events/<campaign>/`:
- events and pairs per controller type, position and split;
- grows, dies and dead band at each threshold (1.05, 1.02, 1.00);
- the exclusion counts: non-recovering slowdowns; truncated events; events needing a dropped sample; events crossing the cut or touching the buffer; merged events and the longest merged window; pairs with a direct-leader dip below 1 m/s; pairs whose controller changes; pairs not scored (pre-fall speed below 2 m/s); followers not recovered by the window end; followers whose minimum falls in the last 5 s;
- whether each type's test set meets the small-type rule;
- six events chosen at random (seed 0) and plotted.

For AstaZero, the comparison with Makridis et al. (2020): our event count against both 39 (their Table 3) and 102 (their Table 2 sums to 102); and growing pairs per position against 39 / 22 / 31 / 23, i.e. 115 of 156 pairs, counting growth both as D > 1.00 and by Eq. 6. Our event rule differs from theirs, so the comparison is a sanity check, not a test.

## 10. Known costs, stated in advance

- Mild amplification (about 1.017 per pair in `Checks/c5_label_check.py`) falls in the dead band of the primary label, and excluding the hardest pairs makes AUROC easier to reach. The 1.02 and 1.00 reports cover this.
- The ACC-max test (last 30% of platoon4) is the same run as its training data. It is a weaker test than a held-out run.
- The small-type rule makes within-type Pass 1 easier to meet: a type that is not judged cannot fail. The report says which types were judged.
- The 1 m/s direct-leader floor removes pairs behind a dip that has already died out, some of which would be labelled *dies*.
