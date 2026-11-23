# DRAFT: pre-registration (not agreed, not binding)

Rationale for each choice, with the numbers behind it: `Docs/prereg_rationale.md`.

> **DRAFT.** This file collects the current proposals so the team can agree or change them. It is not the pre-registration. The binding version will be committed as `Docs/prereg.md` once the team has agreed every item marked ☐. Until then, no event rule, depth ratio D or label is computed on the AstaZero data. Neither event rule below has been run on real data.

Status: proposals as of 21 Nov 2026; section 1 lists what is already decided. Data facts referenced here are in `Docs/data_audit.md`.

## 1. Data and evaluation set-up

Decided (21 Nov 2026), fixed in code and config:
- Pair table: `Data/processed/pairs.parquet`, built by `phantomjam.load_openacc` with `Configs/data.toml`. 539,147 rows.
- Consistency rule: drop samples with |ṡ − Δv| > 0.2 m/s (absolute), with ṡ from the 11-sample Savitzky–Golay filter. The relative reading is kept in the config for reference only.
- Speed bins are 2 m/s wide. Margin curves exclude bins with fewer than 600 rows (60 s) for that controller type, and say so wherever they are shown: human 2–12 m/s; ACC-min 34–36; ACC-max 0–14 (`Docs/data_audit.md` §8.2).
- Scoring: `phantomjam.evaluate.score()`. AUROC and balanced accuracy, overall and within each controller type. 95% percentile intervals from 1000 resamples of whole events, resampled within vehicle × setting. The balanced-accuracy threshold is D̂ = 1.

To agree:
- ☐ **Split.** Suggested, not agreed: `by_run_time_blocks` as the primary split, because it is the only option that tests all three controller types without the test slowdowns appearing in training. It holds out platoon10, platoon9 and 050719_platoon1 for test and platoon8 for val, and uses the last 30% of platoon4 as test with a 60 s buffer. That last part is a weaker test than a held-out run. `lovo` also tests all three, but neighbouring pairs share the held-out car's slowdowns, so it is reported separately (four follower-vehicle folds; its BMW fold is also the position-3 fold). Row counts are in `Docs/data_audit.md` §6.
- ☐ **Noise reference.** Suggested, not agreed: the ACC-min within-chunk speed SD, 3.77 m/s. The noise audit runs on ACC-min only, and the pooled SD (5.04 m/s) includes the switches between speed levels. The η grid:

  | η (% of SD) | 0 | 2 | 3.5 | 5 | 7 | 10 | 15 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | m/s, ACC-min within-chunk SD (suggested) | 0 | 0.075 | 0.132 | 0.188 | 0.264 | 0.377 | 0.565 |
  | m/s, ACC-min pooled SD | 0 | 0.101 | 0.176 | 0.252 | 0.353 | 0.504 | 0.755 |

- ☐ **Near-equilibrium definition.** Suggested, not agreed: v ≥ 2 m/s, |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s within one chunk. That is 38% of pair rows (human 27%, ACC-min 39%, ACC-max 57%).

## 2. Event rule (choose one)

☐ Suggested, not agreed: **Option A**.

### ☐ Option A (build guide)
- An event is a leader dip that falls by **≥ 2 m/s within 10 s** and returns to **within 1 m/s of its starting level inside 60 s**.
- Starting level: the mean leader speed over the **5 s before the fall**.
- Overlapping events merge into one.
- Slowdowns that do not recover are counted and reported, but left out of the analysis.

### ☐ Option B (15 Nov proposal)
- Makridis-style perturbations from a common platoon speed: the platoon first holds a common speed, then the leader perturbs it.
- Our own numeric thresholds, to be agreed:
  - speed spread across the platoon before the event: ≤ ☐ m/s
  - hold time at the common speed: ≥ ☐ s
  - perturbation size and recovery rule: ☐
- Ciuffo et al. 2021 give no numbers for these, so every threshold here is ours and must be fixed before any data are touched.

## 3. Magnitude and label

- ☐ **Magnitude**, measured on the dip only. Choose one reference level:
  - (a) depth below the **pre-event common platoon speed**, the same reference for every car;
  - (b) the design page's build guide: each car's drop from **its own starting level**, the mean of that car's speed over the 5 s before *its* fall.
  - Suggested, not agreed: **(b)**, each car's drop from its own 5 s starting mean.
- Depth ratio D for a pair: the follower's dip depth ÷ its leader's dip depth.
- Reported alongside, not used for labels: Makridis Eq. 6 and Ciuffo's L∞ measure.
- **Label:** *grows* if D > 1.05, *dies* if D < 0.95. Pairs in the dead band 0.95 ≤ D ≤ 1.05 are excluded and their number is reported.
- Every verdict is also reported at thresholds **1.00, 1.02 and 1.05**.

## 4. Pass rules

**Pass 1 (prediction).** The noise-free model's D̂ reaches **AUROC ≥ 0.75 (or balanced accuracy ≥ 0.70)** and beats every baseline, both overall and within each controller type.

**Pass 2 (noise audit).** With GNS training noise, **more than half of growing events read "stable"** at some noise level between **3% and 7% of speed SD**. Plain noise (without the GNS target correction) stays **under 20%** at 10%. Both must hold in **at least 3 seeds**.

☐ Baselines: list to be fixed here before any model is trained. Suggested, not agreed, five baselines:
1. controller type only;
2. short-gap rule;
3. calibrated IDM;
4. IDM with AR(1) noise replaying the recorded leader (cf-uncertainty style);
5. cf-stability MLP.

## 5. Expected counts (for planning, not targets)

- Makridis et al. report 39 events, but their Table 2 sums to 102. ☐ Resolve which count applies before comparing. Suggested, not agreed: report our event count against both 39 and 102 rather than choosing one.
- Per-position growth: 39 / 22 / 31 / 23, i.e. 115 of 156 pairs.

## 6. Open question: small controller types

ACC-max is a single run (platoon4) and human driving is two runs. A controller type may end up with too few events for a meaningful AUROC or interval.

☐ Rule to agree: a minimum event count per type below which per-type results are reported descriptively (with counts and intervals) but not used for pass/fail. Or report per type with counts regardless and judge pass/fail on the overall figure only.

Suggested, not agreed: within-type Pass 1 applies only to a type with **at least 10 growing and 10 dying events**. Other types are reported with counts and intervals and do not count toward pass or fail.

## 7. Sign-off

☐ All items above agreed. ☐ Copied to `Docs/prereg.md` and committed (the commit hash is the pre-registration time stamp).
