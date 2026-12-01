# DRAFT: pre-registration (not agreed, not binding)

Rationale for each choice, with the numbers behind it: `Docs/prereg_rationale.md`.

> **Superseded by `Docs/prereg.md`** (24 Nov 2026), which is binding. This draft is kept for the record.
>
> **DRAFT.** This file collects the current choices so the team can agree or change them. It is not the pre-registration. The binding version will be committed as `Docs/prereg.md` once the team has agreed every item marked ☐. Until then, no event rule, depth ratio D or label is computed on the AstaZero data. Neither event rule below has been run on real data.

Status: choices as of 24 Nov 2026. Items marked "Chosen by Anirudh, pending team agreement" were chosen in a discussion on that date and still need the team's agreement. Section 1 lists what is already decided. Data facts referenced here are in `Docs/data_audit.md`.

## 1. Data and evaluation set-up

Decided (21 Nov 2026), fixed in code and config:
- Pair table: `Data/processed/pairs.parquet`, built by `phantomjam.load_openacc` with `Configs/data.toml`. 539,147 rows.
- Consistency rule: drop samples with |ṡ − Δv| > 0.2 m/s (absolute), with ṡ from the 11-sample Savitzky–Golay filter. The relative reading is kept in the config for reference only.
- Speed bins are 2 m/s wide. Margin curves exclude bins with fewer than 600 rows (60 s) for that controller type, and say so wherever they are shown: human 2–12 m/s; ACC-min 34–36; ACC-max 0–14 (`Docs/data_audit.md` §8.2).
- Scoring: `phantomjam.evaluate.score()`. AUROC and balanced accuracy, overall and within each controller type. 95% percentile intervals from 1000 resamples of whole events, resampled within vehicle × setting. The balanced-accuracy threshold is D̂ = 1.

To agree:
- ☐ **Split.** Chosen by Anirudh, pending team agreement. Reason: `by_run_time_blocks` is the only option that tests all three controller types without the test slowdowns appearing in training. It holds out platoon10, platoon9 and 050719_platoon1 for test and platoon8 for val, and uses the last 30% of platoon4 as test with a 60 s buffer. That last part is a weaker test than a held-out run. `lovo` also tests all three, but neighbouring pairs share the held-out car's slowdowns, so it is reported separately (four follower-vehicle folds; its BMW fold is also the position-3 fold). Row counts are in `Docs/data_audit.md` §6.
- ☐ **Noise reference.** Chosen by Anirudh, pending team agreement. Reason: the noise audit runs on ACC-min only, and the pooled SD includes the switches between speed levels. The reference is the ACC-min within-chunk speed SD, 3.77 m/s. The η grid:

  | η (% of SD) | 0 | 2 | 3.5 | 5 | 7 | 10 | 15 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | m/s, ACC-min within-chunk SD (chosen) | 0 | 0.075 | 0.132 | 0.188 | 0.264 | 0.377 | 0.565 |
  | m/s, ACC-min pooled SD | 0 | 0.101 | 0.176 | 0.252 | 0.353 | 0.504 | 0.755 |

- ☐ **Near-equilibrium definition.** Chosen by Anirudh, pending team agreement. Reason: it keeps the thresholds consistent with the event rule (|a| < 0.2 m/s² matches the 10 s fall). v ≥ 2 m/s, |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s within one chunk. That is 38% of pair rows (human 27%, ACC-min 39%, ACC-max 57%).

## 2. Event rule

☐ Chosen by Anirudh, pending team agreement: **Option A**. Reason: every threshold is on the leader alone, and Option B needs three thresholds no paper gives.

### ☐ Option A (build guide), chosen
- An event is a leader dip that falls by **≥ 2 m/s within 10 s** and returns to **within 1 m/s of its starting level inside 60 s**.
- Starting level: the mean leader speed over the **5 s before the fall**.
- Overlapping events merge into one (rule in section 7).
- Slowdowns that do not recover are counted and reported, but left out of the analysis.

### Option B (15 Nov proposal), not chosen
- Makridis-style perturbations from a common platoon speed: the platoon first holds a common speed, then the leader perturbs it.
- It needs three thresholds that no paper gives, so all would be ours:
  - speed spread across the platoon before the event: ≤ ☐ m/s
  - hold time at the common speed: ≥ ☐ s
  - perturbation size and recovery rule: ☐
- Ciuffo et al. 2021 give no numbers for these.

## 3. Magnitude and label

- ☐ **Magnitude**, measured on the dip only. Chosen by Anirudh, pending team agreement: **(b)**. Reason: option (a) needs a common platoon speed, which Option A does not guarantee, and cars in a platoon run at different speeds.
  - (a) depth below the **pre-event common platoon speed**, the same reference for every car (not chosen);
  - (b) each car's drop from **its own starting level**, the mean of that car's speed over the 5 s before the **leader's** fall (anchoring in section 7, item 1).
- Depth ratio D for a pair: the follower's dip depth ÷ its leader's dip depth.
- Reported alongside, not used for labels: Makridis Eq. 6 and Ciuffo's L∞ measure.
- **Label.** Chosen by Anirudh, pending team agreement. Reason: a ±5% band keeps sensor noise from setting the label (c6: D varies by up to ±3.8% from noise alone on a 2 m/s dip at 5 cm/s speed noise). *Grows* if D > 1.05, *dies* if D < 0.95. Pairs in the dead band 0.95 ≤ D ≤ 1.05 are excluded and their number is reported.
- Every verdict is also reported at thresholds **1.00, 1.02 and 1.05**.
- Known cost: mild amplification (about 1.017 per pair in c5) falls in the dead band, and excluding the hardest pairs makes AUROC easier to reach.

## 4. Pass rules

**Pass 1 (prediction).** The noise-free model's D̂ reaches **AUROC ≥ 0.75 (or balanced accuracy ≥ 0.70)** and beats every baseline, overall and within each controller type that is judged under section 6.

**Pass 2 (noise audit).** With GNS training noise, **more than half of growing events read "stable"** at some noise level between **3% and 7% of speed SD**. Plain noise (without the GNS target correction) stays **under 20%** at 10%. Both must hold in **at least 3 seeds**.

☐ Baselines. Chosen by Anirudh, pending team agreement. Reason: each answers a specific "could something simpler do this?" question. Details are in `Configs/baselines.toml`; every fitted baseline uses the training split only.
1. **Controller type only.** p = share of labelled training pairs of that type that grow; D̂ = 0.5 + p, so D̂ > 1 exactly when p > 0.5. Within one type its AUROC is 0.5 by construction.
2. **Short-gap rule.** Score = −h, where h is the mean of gap ÷ follower speed over the 5 s before the leader's fall (follower speed ≥ 2 m/s). Direction fixed in advance: short headway means grows. For balanced accuracy, the cut h* maximises balanced accuracy on labelled training pairs (ties: middle of the tied range), with D̂ = h*/h. Never refit on validation or test.
3. **Calibrated IDM.** Training split only, one fit per controller type. Rollout fit: each training chunk is simulated with the recorded leader and the speed RMSE is minimised. Optimiser: `scipy.optimize.differential_evolution`, seed 0, default settings. δ fixed at 4. Bounds: v0 15 to 45 m/s; T 0.5 to 4 s; s0 0.5 to 8 m; a 0.1 to 4 m/s²; b 0.1 to 5 m/s². Any fitted parameter at a bound is reported. Reason: bounds chosen before labels to cover the speeds (up to 34.5 m/s) and headways (up to about 3.5 s) in the data; the values are judgement.
4. **IDM with AR(1) noise, replaying the recorded leader.** AR(1) σ and ρ are fitted by the Kalman likelihood, with speed observation noise fixed at 0.02 m/s (the same as our model), on the acceleration the baseline 3 IDM does not explain, training split only, one fit per controller type. D̂ for each (event, pair) is the mean of D over 20 noise seeds. Reason: the naive fit biases ρ low (`Checks/c1_measurement_noise.py`).
5. **cf-stability MLP.** Release v2.2.0 (Zenodo 10.5281/zenodo.23520296; git tag v2.2.0), the version the paper cites, trained on our training split with its published settings, read from `configs/train.yaml` and `configs/model/mlp.yaml` of the release: 3 → 64 → 64 → 1, tanh; lr 1e-3, batch 4096, up to 100 epochs of 300 steps, patience 10; one-step acceleration MSE plus rollout loss (weight 1, 50 steps, 256 segments); warm-up 30 samples, gradient clip 10, float32, seed 0; no stability penalty. The full list is in `Configs/baselines.toml`. Changes our data forces, with reasons (Chosen by Anirudh, pending team agreement):
   - **dv sign:** the release uses v − v_lead, we use v_lead − v; flipped on the way in.
   - **Data source:** our pair-table chunks in the training split, with the pair-table acceleration as target, instead of the release's extracted event sets.
   - **Split:** our split replaces the release's folds.
   - **One model per controller type** (changed 24 Nov 2026, before any training; it replaces one pooled model): one MLP per type, each trained on that type's training data, with no type input, as the release's separate human and ACC views do.
   - **Early stopping:** ACC-min on platoon8, the validation run. Human and ACC-max each on the last 15% in time of their own training data (platoon3; the training part of platoon4), with a 60 s buffer before it; both are taken out of training and never scored. Reason: platoon8 holds only ACC-min.
   - **Optimiser:** Adam, weight decay 0. `train.yaml` does not name the optimiser; Gorodnichev and Moseva (2026), section 4.3, does.
   - **Package versions** differ from the release's pins (not training settings).
   Any further change is recorded and justified in the config before training, never after a score is seen.

**D̂ for model-based predictors** (baselines 3, 4 and 5 and our model). Chosen by Anirudh, 24 Nov 2026, pending team agreement. Pair mode: each follower is simulated alone against its recorded direct leader (speed and position from the pair table), from the recorded gap and speed at the window start (5 s before the leader's fall), at Δt = 0.1 s with semi-implicit Euler; any warm-up history comes from the recorded samples before the window start; simulated speed is clipped at 0; non-positive simulated gaps are counted and reported. The simulated follower speed goes through exactly the window and depth rules used for the labels (start level over the 5 s before the leader's fall; lowest speed from the fall to the leader's recovery plus 20 s). D̂ = simulated follower depth ÷ recorded direct-leader depth. Deterministic for baselines 3 and 5 and for our model's drift (noise off); for baseline 4 the mean of D over noise seeds 0 to 19. Reason: every model is judged on the same stimulus and the same measurement as the label, so differences come from the model alone. Full text in `Configs/baselines.toml` (`[common.dhat_model_based]`).

**What "beats every baseline" means.** Chosen by Anirudh, 24 Nov 2026, pending team agreement. The model's point estimate is higher than each baseline's on the metric by which the bar was met (AUROC, or balanced accuracy if Pass 1 is met through it), on the primary label and the primary split's test set, overall and within each judged type. Bootstrap intervals of the differences are reported but are not part of the rule.

**What "reads stable" means in Pass 2.** Chosen by Anirudh, 24 Nov 2026, pending team agreement. A pair labelled *grows* (primary label) reads "stable" under a trained model if its D̂ < 1.00, with D̂ from the protocol above (drift only). The population is the AstaZero ACC-min test pairs labelled *grows*. Seeds: five training seeds (0 to 4) per arm and noise level; "at least 3 seeds" means at least 3 of these 5. The margin-sign reading (m > 0 at the pair's pre-fall speed) is reported alongside and does not count.

**Pairs without a defined score.** Chosen by Anirudh, 24 Nov 2026, pending team agreement. Pairs whose follower's mean speed over the pre-fall window is below 2 m/s have no short-gap score (baseline 2), so they are left out of scoring for every predictor and counted.

## 5. Expected counts (for planning, not targets)

- Makridis et al. report 39 events, but their Table 2 sums to 102. ☐ Chosen by Anirudh, pending team agreement: report our event count against both 39 and 102 rather than choosing one. Reason: the paper is internally inconsistent.
- Per-position growth: 39 / 22 / 31 / 23, i.e. 115 of 156 pairs.

## 6. Small controller types

ACC-max is a single run (platoon4) and human driving is two runs, so a controller type may have too few pairs for a meaningful AUROC.

☐ Chosen by Anirudh, pending team agreement. Reason: AUROC is scored on pairs and the bootstrap resamples events, so the count is in pairs, with a guard on the number of events. The rule:
- Within-type Pass 1 is judged for a type only if its test set has **at least 10 growing and 10 dying labelled pairs, with each class coming from at least 5 different events**. Dead-band pairs are not counted.
- Other types are reported with counts and intervals and do not count toward pass or fail.
- **Overall AUROC is always judged.**
- A judged type with **fewer than 20 pairs of either class** is reported as "wide interval" next to its verdict, with its bootstrap interval. The flag does not change pass or fail.

## 7. Implementation details (chosen)

All chosen by Anirudh, pending team agreement.

1. **Dip window.** ☐ Each car's starting level is its mean speed over the 5 s before the **leader's** fall starts. Each car's dip is its lowest speed from the leader's fall start to the leader's recovery time plus a **20 s margin**. Reason: anchoring on the leader keeps follower responses out of where we measure; `Checks/c7_search_margin.py` (synthetic, delays up to 3 s per car) shows a 10 s margin misses the back of the platoon (D error 0.102) and 20 s does not (0.000).
2. **Non-recovering follower dip.** ☐ Keep the pair; depth is the lowest speed in the window. Report the number of pairs not back within 1 m/s of their starting level by the end of the window, and the number whose minimum falls in the last 5 s, and report the results with them excluded. Reason: excluding by the follower's response could remove the strongest amplifiers.
3. **Overlapping events.** ☐ Merge by the leader's windows only: an event's window runs from 5 s before its fall to its recovery plus 20 s, and overlapping windows become one event. No length cap; report the number of merged events and the longest. Reason: it keeps event selection free of follower responses.
4. **Short-gap baseline.** ☐ See section 4, baseline 2. Reason: AUROC needs no threshold, and the cut is fitted on training labels only.
5. **IDM calibration.** ☐ See section 4, baseline 3. Reason: fitting on all data would be leakage; per type because ACC-max gaps are about twice ACC-min gaps.
6. **ACC-min on 4 Jul and 5 Jul is one type.** ☐ The day breakdown is reported descriptively and does not count toward pass or fail. Reason: the controller and setting are the same; the days differ in conditions.
7. **Events and chunks.** ☐ Events are found on whole contiguous runs (breaks only at dropped samples), then each event is assigned to one side by its whole window. Events touching the buffer or crossing the ACC-max cut are excluded. Events needing a dropped sample are excluded. The counts are reported. Reason: finding events inside chunks would favour events that recover quickly.

8. **Event detection, step by step.** ☐ Chosen by Anirudh, 24 Nov 2026, pending team agreement. The event leader is car 1, the platoon leader. Events are found on the leader's recorded speed over the whole file (for campaigns with breaks, over each unbroken stretch of it); an event whose window [fall − 5 s, recovery + 20 s] contains a sample missing from the pair table for any pair of the platoon is excluded as "needs a dropped sample", and one whose window runs past the file is excluded as "truncated"; both are counted. The leader's start level at sample k is its mean speed over the 5 s before k. The fall starts at the first k at which the leader's speed within the next 10 s reaches 2 m/s below that level; the first such sample is t_hit. The leader recovers at the first sample after t_hit at which its speed is back within 1 m/s of the start level; it must do so within 60 s of t_hit, otherwise the slowdown is non-recovering (counted, not analysed). The search resumes after the recovery (after t_hit + 60 s for a non-recovering slowdown). Reason: these are the words of Option A made into an algorithm, with nothing chosen after seeing data; the "60 s" counts from the end of the fall, as the rationale's "10 s of fall plus 60 s to recover" assumes.
9. **Small direct-leader dips.** ☐ Chosen by Anirudh, 24 Nov 2026, pending team agreement. A pair whose direct leader dipped by less than 1 m/s gets no D and no label; the number is reported per position. Reason: D's denominator would then be within a few sensor-noise widths of zero (c6 assumes a dip of at least 2 m/s), and the stimulus is no longer event-sized. The platoon leader always dips by at least 2 m/s, so the position-2 pair is never affected.
10. **Makridis and Ciuffo measures (reported alongside, not labels).** ☐ Chosen by Anirudh, 24 Nov 2026, pending team agreement. Makridis Eq. 6 per car: the platoon leader's highest speed in the 5 s pre-fall window minus that car's lowest speed in the dip window; a pair "grows" by this measure if the follower's value exceeds its leader's. Ciuffo L∞ per car: the largest absolute deviation of that car's speed from its own start level in the dip window; per pair, follower ÷ leader. Both use the same windows as D.

## 8. Sign-off

☐ All items above agreed. ☐ Copied to `Docs/prereg.md` and committed (the commit hash is the pre-registration time stamp).
