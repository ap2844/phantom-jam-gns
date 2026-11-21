# DRAFT: pre-registration (not agreed, not binding)

> **DRAFT.** This file collects the current proposals so the team can agree or change them. It is not the pre-registration. The binding version will be committed as `Docs/prereg.md` once the team has agreed every item marked ☐. Until then, no event rule, depth ratio D or label is computed on the AstaZero data. Neither event rule below has been run on real data.

Status: proposals as of 21 Nov 2026. Data facts referenced here are in `Docs/data_audit.md`.

## 1. Data and evaluation set-up (fixed by code, open where noted)

- Pair table: `Data/processed/pairs.parquet`, built by `phantomjam.load_openacc` with `Configs/data.toml`.
- ☐ Consistency-rule reading (relative vs absolute 0.2, |Δv| floor): open, see `HANDOFF.md`.
- ☐ Split: one of the four options in `Docs/data_audit.md` section 6. Not chosen yet.
- ☐ Speed-SD reference for the noise levels: pooled SD (4.80 m/s overall) or within-chunk SD (3.59 m/s); overall or per controller type.
- Scoring: `phantomjam.evaluate.score()`. AUROC and balanced accuracy, overall and within each controller type. 95% percentile intervals from 1000 resamples of whole events, resampled within vehicle × setting. The balanced-accuracy threshold is D̂ = 1.

## 2. Event rule (choose one)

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

- **Magnitude** is measured on the dip only: depth below the pre-event common speed, for each vehicle.
- ☐ Depth ratio D for a pair: follower's dip depth ÷ its leader's dip depth. This wording was added here; confirm it against the design page.
- Reported alongside, not used for labels: Makridis Eq. 6 and Ciuffo's L∞ measure.
- **Label:** *grows* if D > 1.05, *dies* if D < 0.95. Pairs in the dead band 0.95 ≤ D ≤ 1.05 are excluded and their number is reported.
- Every verdict is also reported at thresholds **1.00, 1.02 and 1.05**.

## 4. Pass rules

**Pass 1 (prediction).** The noise-free model's D̂ reaches **AUROC ≥ 0.75 (or balanced accuracy ≥ 0.70)** and beats every baseline, both overall and within each controller type.

**Pass 2 (noise audit).** With GNS training noise, **more than half of growing events read "stable"** at some noise level between **3% and 7% of speed SD**. Plain noise (without the GNS target correction) stays **under 20%** at 10%. Both must hold in **at least 3 seeds**.

☐ Baselines: list to be fixed here before any model is trained.

## 5. Expected counts (for planning, not targets)

- Makridis et al. report 39 events, but their Table 2 sums to 102. ☐ Resolve which count applies before comparing.
- Per-position growth: 39 / 22 / 31 / 23, i.e. 115 of 156 pairs.

## 6. Open question: small controller types

ACC-max is a single run (platoon4) and human driving is two runs. A controller type may end up with too few events for a meaningful AUROC or interval.

☐ Rule to agree: a minimum event count per type below which per-type results are reported descriptively (with counts and intervals) but not used for pass/fail. Or report per type with counts regardless and judge pass/fail on the overall figure only.

## 7. Sign-off

☐ All items above agreed. ☐ Copied to `Docs/prereg.md` and committed (the commit hash is the pre-registration time stamp).
