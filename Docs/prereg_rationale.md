# Pre-registration rationale

Companion to `Docs/prereg.md` (committed 24 Nov 2026; draft: `Docs/prereg_draft.md`). For each of the eight decisions it records what the decision is for, the options considered, why this option was proposed, the evidence, the weak points, which parts are evidence and which are judgement and what would have to be true for the team to choose differently.

Status, 24 Nov 2026: **proposals, not agreed.** Drafted by Claude for Group 7 from the project's literature notes, the data audit (`Docs/data_audit.md`) and the check scripts in `Checks/`. Nothing here has been computed on events, dips or labels from the AstaZero data. The new numbers in this document come from `Checks/c6_prereg_numbers.py`, which uses synthetic data only.

## Why pre-register at all

The label (does a slowdown grow?) depends on choices: what counts as a slowdown, how deep a dip is, where "grows" starts. If those choices are made after looking at labels or results, they can be tuned, knowingly or not, until the model looks good. Fixing them first and committing them with a time stamp (the commit hash) means anyone can check that the rules came before the results. Anything the prereg does not fix stays open to that criticism, so the list of open implementation details at the end of this document matters as much as the eight decisions.

## How to read each section

- **Decision:** what is proposed.
- **What it is for:** the job the decision does in the pipeline.
- **Options considered.**
- **Why this option.**
- **Weak points:** what could go wrong or be criticised.
- **Evidence or judgement:** which parts rest on data or literature and which are a reasoned guess.
- **What would change it:** only before the commit. After the commit a rule that fails is reported as a deviation, not changed.

---

## 1. Event rule

**Decision (Option A).** An event is a leader dip that falls by at least 2 m/s within 10 s and returns to within 1 m/s of its starting level inside 60 s. The starting level is the leader's mean speed over the 5 s before the fall. Overlapping events merge into one. Slowdowns that do not recover are counted and reported, but left out of the analysis.

**What it is for.** It decides which leader slowdowns become events. Every label, count and score afterwards is per event, so this rule fixes the sample.

**Options considered.**
- **A (above):** every threshold is on the leader alone.
- **B (Makridis style):** the whole platoon first holds a common speed, then the leader perturbs it. This needs three numbers: the largest speed spread across the platoon that still counts as "common", how long it must hold and the perturbation size and recovery rule.

**Why this option.**
1. **No label can leak into event selection.** A is defined on the leader's speed alone, so the event list can be built without looking at how any follower responded.
2. **B's numbers have no source.** Ciuffo et al. (2021) start and end events "when all vehicles have similar speeds" but give no numeric threshold. Makridis et al. (2020) give none either. B would mean inventing three thresholds with nothing to anchor them.
3. **Recovering dips only.** A step down that never recovers is a different stimulus. In `Checks/c5_label_check.py` a string-stable platoon gets the old SD ratio R = 1.16 on a non-recovering step, so steps make stable platoons look unstable under some measures. Makridis's perturbations are recovering dips by design: the leader's driver lowers the ACC set speed and resets it once reached.
4. **2 m/s.** Makridis's leader perturbations range from 2.8 to 13.9 m/s, so 2 m/s keeps every size he analysed. It also sits above the leader's background oscillation on constant-speed laps, which Makridis reports at about 1 m/s (from road grade). It equals the 2 m/s speed-bin width used in the margin curves.
5. **Within 10 s.** That is an average deceleration of at least 0.2 m/s², the same value used as the upper limit of steady driving in decision 6. A slow drift does not qualify; a deliberate slowdown does.
6. **Back within 1 m/s inside 60 s.** One metre per second is half the smallest admitted dip, so the leader has clearly come back. Sixty seconds is the length of the pair-table chunks.
7. **5 s starting mean.** Fifty samples at 10 Hz average sensor noise down to about 0.003 m/s (2 cm/s divided by the square root of 50).

**Weak points.**
- The 10 s, 1 m/s, 60 s and 5 s values are judgement. They were proposed by Claude on 10 Nov and written into the design page's build guide; no paper gives them.
- A does not require the followers to be at steady speed when the event starts. A follower may already be speeding up or slowing down. Decision 2 measures each car from its own baseline, which helps but does not remove this.
- On constant-speed laps the road-grade oscillation grows from about 1 m/s at the leader to about 4 m/s at car 5 (Makridis 2020). That oscillation sits inside followers' dips and adds spread to D at the back of the platoon.
- A 5 s mean does not average out slow oscillations. A wave with a 30 s period (0.2 rad/s, near the peak of measured ACC gain in Gunter et al. 2020a) moves the 5 s mean.
- The number of events is unknown until extraction. Makridis's count is 39 or 102 (decision 8).

**Evidence or judgement.** The choice of A over B and the recovering-dip condition rest on evidence (no published thresholds; c5). The 2 m/s floor rests on Makridis's reported range. The other four numbers are judgement, chosen to be consistent with each other and with the data layout.

**What would change it.** A source that gives numeric event thresholds for openACC data; or a team view that matching Makridis's event definition matters more than avoiding invented thresholds.

---

## 2. Dip size (magnitude reference)

**Decision (b).** Each car's dip depth is its own mean speed over the 5 s before its own fall, minus its lowest speed in the event. Reported alongside, not used for labels: Makridis's Eq. 6 (leader's maximum minus that car's minimum) and Ciuffo's L-infinity magnitude.

**What it is for.** These depths are the numerator and denominator of D.

**Options considered.**
- **(a)** depth below the pre-event common platoon speed, the same reference for every car.
- **(b)** each car's drop from its own starting level.

**Why this option.**
1. **(a) needs a common platoon speed, and Option A does not require one.** Under A the followers need not be at the leader's speed when the event starts, so "the common platoon speed" is not defined. (a) belongs with Option B.
2. **Cars in a platoon run at different speeds.** In the ACC-min runs the leader never exceeds 27.7 m/s while cars at positions 3 to 5 reach 34.5 m/s (`Docs/data_audit.md`, section 4). A shared reference would fold those offsets into the depth.
3. **Dip only.** Depth to the minimum cannot be set by an overshoot. Ciuffo's L-infinity magnitude takes the largest deviation in either direction, so an ACC overshoot above the starting speed can become "the magnitude" (Ciuffo et al. 2021, Eq. 3). Reporting it alongside keeps the comparison.

**Weak points.**
- "Its own fall" needs a rule for where a follower's fall starts and how long to search for it. That rule is not yet written (see the open details at the end).
- A follower that is still accelerating before its fall has a moving baseline. Its 5 s mean is then too low or too high.
- Ignoring the overshoot is a choice. A platoon whose overshoots grow while its dips shrink would be called "dies".

**Evidence or judgement.** Reason 1 is logic. Reason 2 is measured in the data audit. Reason 3 is from Ciuffo's definition. The 5 s window is judgement, shared with decision 1.

**What would change it.** Choosing Option B in decision 1 would make (a) the natural choice.

---

## 3. Label and thresholds

**Decision.** For each leader and follower pair in an event, D = follower's dip depth ÷ its direct leader's dip depth (Ciuffo's strict ratio). The pair grows if D > 1.05 and dies if D < 0.95. Pairs with 0.95 ≤ D ≤ 1.05 are excluded and their number reported. Every verdict is also reported at thresholds 1.00, 1.02 and 1.05.

**What it is for.** It turns each pair's response into the label the model is scored on.

**Options considered.**
- The SD ratio R (standard deviation of follower speed ÷ that of the leader), the 29 Oct label.
- D with no dead band (grows if D > 1), as Ciuffo and Makridis judge stability.
- D with a dead band.

**Why this option.**
1. **D, not R.** In `Checks/c5_label_check.py`, R depends on the window and on what the leader does: a string-stable set reads R = 1.16 when the leader slows and does not recover. D reads 1.00 there.
2. **Per pair.** Pairs are the unit of analysis (11 Nov), and the strict ratio is the field's per-pair measure.
3. **A dead band, because D wobbles near 1 from measurement alone.** `Checks/c6_prereg_numbers.py` gives a leader and follower the same cosine dip (true D = 1), adds white speed noise and measures D as above. 95% of results fall in:

| Speed noise | 2 m/s dip | 3 m/s dip | 5 m/s dip |
| --- | --- | --- | --- |
| 0.02 m/s (OxTS spec) | 0.984 to 1.016 | 0.989 to 1.011 | 0.993 to 1.007 |
| 0.05 m/s | 0.964 to 1.038 | 0.975 to 1.026 | 0.984 to 1.016 |

   A ±5% band keeps sensor noise from setting the label even on the smallest admitted dip with noise 2.5 times the sensor spec. A ±2% band would not at 5 cm/s. Speed noise has not been measured directly on AstaZero; the data audit found the gap signal much smoother than its 2 cm spec implies (section 5.1), which suggests the speed noise is not above spec either.
4. **Report three thresholds.** For models near the edge of stability, the threshold decides the verdict. In Gorodnichev and Moseva (2026), Table S33, the calibrated IDM's share of unstable equilibria is 0.65 at 1.00, 0.15 at 1.02 and 0.00 at 1.05. Reporting all three shows whether a conclusion depends on our choice.

**Weak points.**
- **Mild amplification falls in the dead band.** In c5, the unstable IDM set U grows a slow dip to D = 1.07 over four pairs. That is about 1.017 per pair, well inside the band. Under the primary 1.05 label, mildly amplifying pairs are excluded rather than labelled "grows". The label therefore means "clearly grows" against "clearly dies". The 1.00 and 1.02 reports cover the rest. The team should accept this knowingly.
- The dead band has no published precedent. Ciuffo and Makridis use 1 with no band; cf-stability's audit threshold of 1.02 on gain is the closest thing found.
- The noise check covers sensor noise only. The follower's own driving variability also spreads D. That variability is real behaviour and part of what the model must predict, so it is not a reason to widen the band.

**Evidence or judgement.** D over R, the dead band's width and the three-threshold report rest on simulations and published tables. The choice of 1.05 over, say, 1.04 is judgement within the range the noise check allows.

**What would change it.** Evidence that AstaZero's speed noise is far above 5 cm/s would argue for a wider band. A team preference for labelling mild amplification would argue for 1.02 as primary, accepting more noise in the labels.

---

## 4. Split

**Decision.** `by_run_time_blocks` is the primary split. Test: platoon10 (human), platoon9 and 050719_platoon1 (ACC-min) and the last 30% of platoon4 (ACC-max) with a 60 s buffer. Validation: platoon8. Training: the rest. Leave-one-vehicle-out (`lovo`) is reported separately.

**What it is for.** The model must be scored on slowdowns it never trained on.

**Options considered** (row counts in `Docs/data_audit.md`, section 6).

| Option | Tests human | Tests ACC-min | Tests ACC-max | Problem |
| --- | --- | --- | --- | --- |
| 1. By run | yes | yes | no | ACC-max is one run, so it is either all train or all test |
| 2. By day | no | yes | no | 5 Jul holds only ACC-min runs |
| 3. Leave one vehicle out | yes | yes | yes | The held-out car's leader and follower are in training at the same moments, so the same slowdowns are seen in training |
| 4. By run plus time blocks | yes | yes | yes | ACC-max test comes from the same run as its training data |

**Why this option.** It is the only option that tests all three controller types without the test slowdowns appearing in training. The 60 s buffer keeps ACC-max training and test blocks apart in time.

**Weak points.**
- The ACC-max test (13,172 rows, about 22 minutes of follower time) is the same run, day, vehicle order and calibration as its training part. It is a weaker test than a held-out run.
- Human driving is two runs: platoon3 trains and platoon10 tests. The two runs have different vehicle orders, which helps, but it is one run each.
- An event can last longer than 60 s (up to 10 s of fall plus 60 s to recover, plus the 5 s starting window). Whether events that cross the cut are dropped or assigned to one side is not yet fixed (open detail 7).
- In `lovo`, the BMW fold is also the position-3 fold, because the BMW is always third. Vehicle and position effects cannot be separated there.

**Evidence or judgement.** The table is a fact about the files. Choosing option 4 over option 3 as primary is judgement: we rank "no shared slowdowns" above "a different run".

**What would change it.** More ACC-max data (for example ZalaZONE's long-gap runs) would allow a held-out ACC-max run and make option 1 sufficient.

---

## 5. Noise reference

**Decision.** Training-noise levels η are stated as a percentage of the ACC-min within-chunk speed SD, 3.77 m/s. The grid is 0, 2, 3.5, 5, 7, 10 and 15%, which is 0, 0.075, 0.132, 0.188, 0.264, 0.377 and 0.565 m/s.

**What it is for.** Pass 2 says the GNS-style arm flips growing events to "stable" somewhere between 3% and 7% of speed SD. That window is relative, so the reference decides which η in m/s the window covers.

**Options considered** (`Docs/data_audit.md`, section 8.1).

| Reference | SD (m/s) | 5% in m/s |
| --- | --- | --- |
| ACC-min within-chunk (proposed) | 3.77 | 0.188 |
| ACC-min pooled | 5.04 | 0.252 |
| All types pooled | 4.86 | 0.243 |

**Why this option.**
1. **ACC-min only.** The noise audit runs on ACC-min, which has the most data (10.48 follower-hours). The reference should describe the data the audit trains on.
2. **Within-chunk, not pooled.** The pooled SD includes lap-to-lap set-speed changes and stops between chunks. Those are not the speed fluctuations a model sees inside a training window. Using the pooled SD would raise every noise level by about a third (5.04 ÷ 3.77 = 1.34).
3. **The window comes from relative results.** In `Checks/c2_scaling.py` (linear model, least squares), the flip point stays at 4.5 to 5.1% of follower speed SD when the speed spread is scaled eightfold. It moves to 3.2% and 6.5% when the leader's time scale changes. The 3 to 7% window covers that range.

**Weak points.**
- C2's "speed SD" is the stationary SD of a simulated process. The within-chunk SD over 60 to 120 s chunks is the closest real-data analogue, but it is not the same quantity. Choosing it is part of the prediction being tested.
- C2 is linear and least squares. Whether a trained network flips in the same window is untested; that is what the audit finds out.

**Evidence or judgement.** The SD values are measured. Reasons 1 and 2 are reasoning about what the quantity should describe. The mapping from C2's SD to the within-chunk SD is judgement.

**What would change it.** Running the audit on all types, or evidence that the pooled SD is closer to C2's quantity.

---

## 6. Near-equilibrium definition

**Decision.** A pair row is near equilibrium if v ≥ 2 m/s, |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s in a row within one chunk. That is 38% of pair rows (human 27%, ACC-min 39%, ACC-max 57%).

**What it is for.** The stability margin m is defined at steady following (Δv = 0, a = 0). This definition marks where the data actually contain steady following, per speed bin and type, so we can say where a margin reading is backed by data. How Person 2 uses it inside the model is Person 2's spec.

**Why this option.**
1. **v ≥ 2 m/s** excludes standstill, which would otherwise meet the definition trivially.
2. **|a| < 0.2 m/s²** matches decision 1: a leader event needs an average deceleration of at least 0.2 m/s², so a row cannot be both "steady" and "in a slowdown" by these definitions.
3. **5 s** matches the event's starting-mean window.
4. **|Δv| < 0.5 m/s** is about 3% of the mean speed of 18.3 m/s.

**Weak points.**
- All four thresholds are judgement. Tighter ones would leave too little coverage; looser ones would let slowdowns count as steady.
- Coverage is uneven. In every type the share is 0 below 12 m/s and low between 20 and 24 m/s (`Docs/data_audit.md`, section 8.2). Margin readings there are not backed by steady-following data and should be marked so.

**Evidence or judgement.** Judgement, chosen for consistency with decision 1. The coverage figures are measured.

**What would change it.** A model spec from Person 2 that needs a stricter or looser notion of steady following.

---

## 7. Small controller types

**Decision.** Pass 1 is judged within a controller type only if that type has at least 10 growing and 10 dying events. Other types are reported with counts and intervals but do not count toward pass or fail.

**What it is for.** Pass 1 asks for AUROC ≥ 0.75 overall and within each type. AUROC compares growing with dying events, so it needs enough of both. Human driving is two runs and ACC-max one, so these types may have few events.

**Options considered.**
- Judge every type regardless of count.
- A minimum count per type (proposed).
- Judge on the overall figure only and report types descriptively.

**Why this option.** `Checks/c6_prereg_numbers.py` gives the approximate 95% interval for a true AUROC of 0.75 (Hanley and McNeil 1982):

| Growing / dying events | 95% interval |
| --- | --- |
| 5 / 5 | 0.43 to 1.00 |
| 10 / 10 | 0.53 to 0.97 |
| 20 / 20 | 0.60 to 0.90 |
| 40 / 40 | 0.64 to 0.86 |

At 10 of each, a model that meets the 0.75 bar can just be told apart from chance (lower end above 0.5). At 5 of each it cannot. Ten is about the smallest count where a within-type verdict means anything.

**Weak points.**
- The 10 was proposed as judgement on 21 Nov; this check came afterwards and supports it. The Hanley and McNeil formula is an approximation; `score()` gives bootstrap intervals once events exist.
- Even at 10 of each the interval is very wide (0.53 to 0.97). A type that qualifies still gives weak evidence.
- The rule makes Pass 1 easier to meet: a type with few events cannot fail it. The report must say which types were judged and which were not.
- Expected counts are small. Makridis has 115 of 156 pairs growing, so at most about 41 pairs do not grow, before the dead band removes more and before splitting by type.

**Evidence or judgement.** The threshold is judgement, supported by the interval calculation.

**What would change it.** Event counts after extraction cannot change the rule (it is fixed before counting). A team view that within-type results should never decide pass or fail would mean judging on the overall figure only.

---

## 8. Baselines and the comparison count

**Decision.** The model must beat five baselines:
1. controller type only;
2. a short-gap rule;
3. a calibrated IDM;
4. IDM with AR(1) noise replaying the recorded leader (cf-uncertainty's control);
5. the cf-stability MLP.

Our event count is reported against both 39 and 102.

**What it is for.** A score means little without something to beat. Each baseline answers a specific "could something simpler do this?" question.

**Why these five.**
1. **Type only.** If ACC-min platoons mostly amplify, the label is partly predictable from the type alone. A model that cannot beat this has learned nothing beyond the controller label (added 11 Nov).
2. **Short-gap rule.** The physical rule of thumb: short time gaps amplify, long gaps attenuate (openACC paper, section 4.4, for ZalaZONE; Ciuffo et al. 2021).
3. **Calibrated IDM.** The standard physics model. In cf-stability, the IDM calibrated on OpenACC ACC data sits at a median peak gain of 1.026 (Table S6) and flags only 0.05 of equilibria unstable (Table 5), while learned networks flag 0.96 to 1.00. It tests whether learning adds anything over a classical fit, and it may call ACC stable where the data say otherwise.
4. **IDM with AR(1) noise, replaying the recorded leader.** The closest published protocol: cf-uncertainty simulates platoons behind measured openACC leaders with this model as a control.
5. **cf-stability MLP.** The closest published learned model. It tests whether our noise head and likelihood add anything over theirs.

**Why both 39 and 102.** Makridis et al. (2020) report 39 perturbations in the stability analysis (Table 3), but their Table 2 sums to 102 (41 + 44 + 17 by magnitude). The paper is internally inconsistent, so we compare against both and against the per-position growth counts (39, 22, 31 and 23 of 39; 115 of 156 pairs).

**Weak points.**
- Baselines 2 to 5 each need a spec before any model is trained: the gap threshold for the short-gap rule, the calibration method and data for the IDM (training split only), the noise parameters for baseline 4 and the cf-stability release and training settings for baseline 5.
- The 11 Nov plan also compared against one of cf-uncertainty's learned models. That was moved to the paper on 20 Nov.
- Our event rule differs from Makridis's, so the count comparison is a sanity check, not a test.

**Evidence or judgement.** The choice of baselines rests on the literature. Which specific versions to run is not yet fixed.

**What would change it.** A baseline that cannot be run on our data in time would be dropped and the drop reported.

---

## Open details to fix before the commit

The eight decisions leave these unfixed. Each must be decided and written into `Docs/prereg.md` before any event, dip or label is computed, or the pre-registration does not cover it.

1. How a follower's fall start is found, and the window in which its dip is searched for.
2. What happens when a follower's dip does not recover within the event.
3. How overlapping events merge (by the leader's windows, or by any car's).
4. The short-gap rule's threshold (baseline 2).
5. The IDM calibration method and data (baseline 3).
6. Whether ACC-min on 4 Jul and on 5 Jul count as one type (HANDOFF.md, open item).
7. Whether chunk boundaries and the ACC-max time-block cut may split an event, or events are found on whole runs and assigned to one side.

## Decisions log (24 Nov 2026)

Chosen by Anirudh in a discussion on 24 Nov 2026, pending team agreement. Where a choice differs from the proposal above, the difference and the reason are given. The seven open details above are all resolved here.

**Decisions**
1. **Label.** Primary threshold 1.05, with 1.02 and 1.00 reported. As proposed. A ±5% band sits just above the ±3.8% that sensor noise alone can cause (c6, 5 cm/s, 2 m/s dip).
2. **Event rule.** Option A. As proposed. Option B needs three thresholds no paper gives.
3. **Split.** `by_run_time_blocks` as primary, `lovo` reported separately. As proposed.
4. **Small controller types.** Differs from the proposal. The proposal counted events (10 growing and 10 dying events). The choice counts labelled pairs: at least 10 growing and 10 dying pairs in the test set, each class from at least 5 different events. Overall AUROC is always judged. A judged type with under 20 pairs of either class is flagged "wide interval". Reason: an event has up to four pairs, so an event-level label is ambiguous (one event can hold both classes), AUROC is scored on pairs, and the bootstrap resamples events. Caveat: the c6 intervals in section 7 assume independent samples. Pairs in one event are correlated, so the true intervals are wider, and the 5-event minimum only partly guards against this.
5. **Magnitude.** (b), each car's own starting level, as proposed. The starting level is now measured over the 5 s before the **leader's** fall, not the car's own fall (see open detail 1).
6. **Noise reference, near-equilibrium definition, baseline list, 39-and-102 count.** Confirmed as proposed.

**Open details**
1. **Dip window.** Differs from the wording of decision 2 ("its own fall"). Each car's start level and dip are measured in windows anchored on the leader's fall: 5 s before it for the level; from it to the leader's recovery plus 20 s for the dip. Reason: no follower response decides where to measure. The 20 s margin comes from `Checks/c7_search_margin.py` (synthetic; assumed delays up to 3 s per car, linear follower): 10 s gives a D error of 0.102, 20 s gives 0.000.
2. **Non-recovering follower dip.** Keep the pair, report counts and a sensitivity analysis with them excluded.
3. **Overlapping events.** Merge by the leader's windows, no cap.
4. **Short-gap baseline.** Score −h, cut h* fitted on training labels only, direction fixed in advance.
5. **IDM calibration.** Training split only, one fit per type, rollout fit. Bounds (v0 15 to 45 m/s; T 0.5 to 4 s; s0 0.5 to 8 m; a 0.1 to 4 m/s²; b 0.1 to 5 m/s²), δ = 4, `differential_evolution` with seed 0 and default settings, are fixed in `Configs/baselines.toml`. They cover the speeds (up to 34.5 m/s) and headways (up to about 3.5 s) in the data; the values are judgement. Any fitted parameter at a bound is reported.
6. **ACC-min on 4 and 5 Jul.** One type, with a descriptive breakdown by day.
7. **Events and chunks.** Found on whole contiguous runs, assigned to one side by the whole window; events crossing the cut, touching the buffer or needing a dropped sample are excluded.

**Baselines 4 and 5 (left unspecified in section 8).** Baseline 4: AR(1) σ and ρ fitted by the Kalman likelihood (speed observation noise fixed at 0.02 m/s, as in our model) on the acceleration the baseline 3 IDM does not explain, training split only, one fit per type, 20 noise seeds. A naive lag-1 fit was rejected because it biases ρ low (`Checks/c1_measurement_noise.py`). Baseline 5: cf-stability v2.2.0 with its published settings (read from the release's `configs/train.yaml` and `configs/model/mlp.yaml`, code only, nothing run), trained on our training split. Five changes are forced by our data and listed with reasons in `Configs/baselines.toml`: the dv sign (the release uses v − v_lead), our pair table as data source, our split and validation run for early stopping, one pooled model without type input (the validation run is ACC-min only), and package versions. Both baselines are in `Configs/baselines.toml`.

**Later on 24 Nov 2026 (Step 0, before the pre-registration commit).** Chosen by Anirudh, pending team agreement, except where marked "decided by Claude": the instruction was to close any remaining gap in the draft and record the choice here.

1. **Baseline 5, one model per controller type.** Replaces one pooled model. Reason: the release trains separate human and ACC views, and baselines 3 and 4 are per type too. Early stopping: ACC-min on platoon8; human and ACC-max each on the last 15% in time of their own training data, with a 60 s buffer before it, both taken out of training. Reason: platoon8, the only validation run, holds only ACC-min. Recorded in the forced-changes list of `Configs/baselines.toml`.
2. **Baseline 5 optimiser: Adam, weight decay 0.** `train.yaml` of the release does not name the optimiser; Gorodnichev and Moseva (2026), section 4.3, names Adam. No weight decay is named, so Adam's default (0) is used.
3. **D̂ for model-based predictors (baselines 3, 4, 5 and our model).** Pair mode: each follower is replayed alone against its recorded direct leader, from the recorded state at the window start, and the simulated follower speed goes through exactly the window and depth rules used for the labels. D̂ = simulated follower depth ÷ recorded direct-leader depth. Deterministic for baselines 3 and 5 and our model's drift; mean over 20 noise seeds for baseline 4. Reason: every predictor sees the same stimulus and is measured the same way as the label, so differences in D̂ come from the model. Replaying the recorded leader (not a simulated one) keeps errors from compounding down the platoon, which would make the back pairs a test of the front pairs.
4. **Baseline 1's D̂ (decided by Claude).** D̂ = 0.5 + p, with p the training share of growing pairs of that type, so the D̂ = 1 threshold of `score()` means "predict grows when most training pairs of this type grow". Reason: the baseline needed a number on the D̂ scale; this mapping changes nothing about its ranking.
5. **"Beats every baseline" (decided by Claude).** Point estimates on the metric through which the bar was met, primary label, primary split's test set, overall and within each judged type. Reason: the draft did not say which metric or which estimate. Intervals of the differences are reported, not required, because with tens of pairs per type a significance requirement would make Pass 1 nearly impossible to meet and the comparison is a minimum, not the claim.
6. **"Reads stable" in Pass 2 (decided by Claude).** A growing pair reads stable if D̂ < 1.00 from the drift-only replay; population: AstaZero ACC-min test pairs labelled grows; five training seeds, at least 3 of 5 must meet both conditions. Reason: the draft gave the shares and the noise window but not the reading, the population or the number of seeds. Using D̂ ties the audit to the same measurement as the label; the margin sign is reported alongside.
7. **Pairs without a short-gap score (decided by Claude).** Follower pre-fall mean speed below 2 m/s: left out of scoring for every predictor and counted. Reason: every predictor must be scored on the same pairs; the condition is on the pre-fall window, so no response leaks in.
8. **Event detection steps (decided by Claude).** Fall start = first sample at which the leader's speed within the next 10 s reaches 2 m/s below its 5 s mean; recovery = first return within 1 m/s of that level after the 2 m/s drop is reached, within 60 s of it; the search resumes after recovery. Reason: Option A's words left the fall start, the origin of the 60 s and the restart of the search open. The first qualifying sample is used because a later one would put the start level inside the fall.
9. **Minimum direct-leader dip of 1 m/s (decided by Claude).** Pairs whose direct leader dipped less get no D and no label, and are counted per position. Reason: D is a ratio, and its denominator for pairs further back can be near zero once a dip has died out; c6's noise band assumes a dip of at least 2 m/s. One metre per second is half the event floor and the same as the recovery tolerance. The cost: a dip that dies out early stops producing labels further back, which removes some "dies" pairs behind an already-dead dip; the number is reported.
10. **Makridis Eq. 6 and Ciuffo L∞ (decided by Claude).** Makridis: platoon leader's highest speed in the 5 s pre-fall window minus the car's lowest speed in the dip window. Ciuffo: the car's largest absolute deviation from its own start level in the dip window. Both use the same windows as D. Reason: they were to be reported alongside but had no operational definition here.

**Superseded later on 24 Nov 2026:** Adding other openACC campaigns. The prereg stays on AstaZero. The pre-registration now adds the other openACC campaigns that pass the data-quality rules (see `Docs/prereg.md`); AstaZero remains the primary data set and the only one used for the noise audit.

## Sources

- Ciuffo, B. et al. (2021). Requiem on the positive effects of commercial adaptive cruise control on motorway traffic and recommendations for future automated driving systems. *Transportation Research Part C* 130:103305. Sections 3.2 and 5.3, Eq. 3.
- Gorodnichev and Moseva (2026). String stability of learned car-following models: audit, differentiable penalties, a certified hybrid and corridor-level validation. *Mathematics* 14(22):4152. DOI 10.3390/math14224152. Table 5; supplement Tables S6 and S33. Code: github.com/Gorod89/cf-stability (release v2.2.0, DOI 10.5281/zenodo.23520296).
- Gorodnichev and Moseva. cf-uncertainty, v1.5.2 (code and README): github.com/Gorod89/cf-uncertainty.
- Gunter, G., Janssen, C., Barbour, W., Stern, R. E. and Work, D. B. (2020). Model-based string stability of adaptive cruise control systems using field data. *IEEE Transactions on Intelligent Vehicles* 5:90 to 99. arXiv:1902.04983.
- Hanley, J. A. and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology* 143(1):29 to 36.
- Makridis, M. et al. (2020). Empirical study on the properties of adaptive cruise control systems and their impact on traffic flow and string stability. *Transportation Research Record* 2674(4):471 to 484. Tables 2 and 3, Eq. 6.
- Makridis, M., Mattas, K., Anesiadou, A. and Ciuffo, B. (2021). OpenACC. An open database of car-following experiments to study the properties of commercial ACC systems. *Transportation Research Part C* 125:103047. Section 4.4, Table 4.
- Project files: `Docs/data_audit.md`; `Checks/c2_scaling.py`, `Checks/c5_label_check.py`, `Checks/c6_prereg_numbers.py`.

**24 Nov 2026, Step 1 (all openACC campaigns, before the pre-registration commit).** Decided by Claude on Anirudh's instruction, recorded before any event, dip, D or label exists on any campaign.

11. **Other campaigns.** All seven openACC campaign folders were listed; all are under 500 MB and were downloaded. Each was audited like AstaZero (`Docs/data_audit_<campaign>.md`). The data-quality exclusion rules were set by Anirudh; the operational readings are mine: "per-car speed" = a speed column for the cars of at least one direct pair; "followers" = direct pairs (Speed(p−1), Speed(p), IVS(p−1)) in the best file; the correlation is the pooled Pearson r of the Savitzky–Golay gap rate against the speed difference over every pair and file, samples with follower speed above 1 m/s, before any drop rule. Reason: the same check as the AstaZero audit, on raw data, so it cannot be tuned by the cleaning rules. **Only AstaZero passes.** ZalaZONE (pooled r 0.940), Vicolungo (0.36), Cherasco (0.62) and JRC low speed (0.988) fail the correlation rule; Casale, Cherasco and JRC low speed have fewer than three followers; the one-vehicle campaign has no gap column. The ZalaZONE result does not depend on the reading: per-pair median 0.976, 26% of pairs at or above 0.99, and at most 0.948 under time shifts of up to ±1 s.
12. **Pair tables for the other campaigns.** Built with the AstaZero rules unchanged (`phantomjam.load_campaign`). One rule is added because the files need it: samples with a missing speed or gap are dropped first, and a time step other than 0.1 s breaks the series. Controller type is taken per sample from the follower's Driver column, or from the file's ACC flag where there is none.
13. **Event detection on the leader's whole series.** Replaces "stretches where every pair is present" in the draft's item 8. Events are detected on the platoon leader's recorded speed over the whole file; an event whose window contains a sample dropped from any pair is then excluded and counted. Reason: detecting only within complete stretches would hide those events instead of counting them, and the draft asks for the count. The rule depends on the leader alone, so it is still free of follower responses.
14. **Pairs whose follower changes controller within the window** (other campaigns only; AstaZero's Driver columns are constant per file) get no D and no label and are counted. Reason: the pair's controller type would be undefined.
15. **Mixed-type events** (other campaigns only). `score()` requires one controller type per event; where an event's pairs differ in type, the event is split into one scoring unit per type (`event_id` + type), and the split is reported.
