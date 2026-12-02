# Stored stability margins

Margin m = ½ f_v² − f_Δv f_v − f_s (s⁻²) of a model at an equilibrium a(s*, Δv = 0, v) = 0, with f_s, f_Δv, f_v the derivatives of its acceleration with respect to gap, Δv = v_leader − v and speed. m < 0 reads as string-unstable at that equilibrium, m ≥ 0 as stable. The margin is a read-out only; it is in no loss. **Nothing below was recomputed from a model.** Everything from `Extensions/` is post hoc.

## 1. U-roll, V-ft and the noise arms (stored table, copied)

Copied row for row from `Extensions/Results/stage10/OVERNIGHT_SUMMARY.md`, section I8 (its M-roll row is left out). *Share* = share of solved per-speed-bin equilibria with m ≥ 0, so 1 − share is the share with a negative margin. Columns h / min / max are human, ACC-min and ACC-max.

| model | share h / min / max | mean margin h / min / max | R4 pass (seeds) | R5 pass (seeds) | human read unstable |
|---|---|---|---|---|---|
| U-roll | .029/.000/.050 | -0.017/-0.071/-0.056 | 2/5 | 1/5 | .971 |
| V-ft | .022/.006/.064 | -0.017/-0.078/-0.085 | 4/5 | 1/5 | .978 |
| N-clean | .027/.000/.025 | -0.021/-0.090/-0.069 | 1/5 | 1/5 | .973 |
| N-plain | .029/.000/.025 | -0.022/-0.095/-0.101 | 1/5 | 1/5 | .971 |
| N-corr | .821/.600/.250 | +0.012/+0.027/-1.973 | 2/5 | 5/5 | .179 |
| N-sham | .000/.000/.100 | -0.016/-0.071/-0.003 | 4/5 | 0/5 | 1.000 |
| N-part50 | .025/.000/.128 | -0.012/-0.045/-0.617 | 2/5 | 1/5 | .975 |

Definitions behind that table (`Extensions/Src/phantomjam/stage10/margins.py`, `analyses.py`, `summarize.py`): 8 quantile bins of each type's **training** speeds; equilibrium gap searched in the 5th to 95th percentile of the training gaps of the bin; seeds 0 to 4, validation-selected checkpoints; V-ft is read per follower vehicle. "R4 pass (seeds)" counts seeds whose ACC-min share is below the ACC-max share; "R5 pass" counts seeds whose human share is above the pooled ACC share; "human read unstable" is 1 − the human share. The noise arms (`N-*`) are U-roll-type nets trained for a fixed 100 epochs: clean, input noise without target correction (plain), with it (corr), with an independent sham correction (sham), and with half the correction (part50).

## 2. Our main model (early monotone run), summarised from the stored curves

From `Results/main_model_early/margin_curves.csv`: 5 seeds; fixed 2 m/s speed bins of each type; equilibrium gap searched in the 5th to 95th percentile gap band of all rows of the type (`Src/phantomjam/margin.py`). A case is one speed bin of one seed.

| Type | Cases | Solved | m < 0 | m ≥ 0 | Median m | Range of m | Median f_s | Median f_Δv | Median f_v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| human | 50 | 30 | 25 | 5 cases, at 23.1 to 24.7 m/s | −0.0014 | −0.0036 to +0.0004 | +0.0017 | +0.1091 | −0.0025 |
| ACC-min | 85 | 80 | 73 | 7 cases, at 0.2 to 3.0 m/s | −0.0611 | −0.1392 to +0.0266 | +0.0807 | +0.2082 | −0.0670 |
| ACC-max | 35 | 30 | 30 | none | −0.0091 | −0.0111 to −0.0071 | +0.0128 | +0.1719 | −0.0202 |
| all | 170 | 140 | 128 | 12 cases | −0.0214 | −0.1392 to +0.0266 |  |  |  |

Cases without an equilibrium in the gap band: 30 of 170.

## How to read these

- For the main model, U-roll, V-ft and the clean, plain, sham and part50 arms, the margin is negative in **most but not all** solved cases (main model: 128 of 140).
- That does **not** hold for the corrected arm (`N-corr`): its share of non-negative margins is .821 for human and .600 for ACC-min, so there most solved cases of those two types are non-negative. Its replayed D̂ is also much worse than the other arms' (test Spearman .460 at the selected checkpoint, section I5 of the same file).
- **These definitions differ from the R4 and R5 of `Results/exploratory/`** (exploratory, not agreed by the team). There, R4 is the ordering of **measured** D between ACC-min and ACC-max, plus the share of speed-bin × seed cases with m(ACC-min) < m(ACC-max) where both types have an equilibrium; R5 compares measured D of human and ACC drivers only, with no model-side reading. The pass counts above use other speed bins, another support set and another statistic, so the two sets of numbers must not be mixed.
- A local margin is a statement about small perturbations around an equilibrium. D is the depth ratio of a finite dip. The stored table's own comparison of the margin's class with the replayed D̂'s class on test pairs (column "D2 disagree", section I5) shows them disagreeing on 10% to 47% of pairs, depending on the arm and checkpoint.
