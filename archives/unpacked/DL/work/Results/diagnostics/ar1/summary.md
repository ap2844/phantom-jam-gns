# Supplementary IDM + AR(1) audit

Registered baseline predictions and scoring are unchanged. This diagnosis uses the original twenty seeds and all 84 frozen scored test pairs.

| Predictor | Spearman | MAE | Signed D bias |
| --- | ---: | ---: | ---: |
| deterministic_idm | 0.7689 | 0.1144 | -0.1120 |
| registered_20seed_mean | 0.0867 | 0.1163 | -0.0492 |
| zero_initial_residual_20seed_mean | 0.1717 | 0.1043 | -0.0413 |
| dip_of_20seed_mean_speed_not_registered | 0.3920 | 0.1277 | -0.1133 |

## Evidence against an implementation/aggregation error

- Every saved seed has the same unique event/pair keys and original row order. Recomputed twenty-seed means and SDs agree with stored outputs within 6e-11.
- Stationary-to-innovation conversion is correct. Recomputed training likelihoods agree within 1.2e-10; scalar and dense filters agree within 9.1e-13.
- Replay uses recorded direct-leader speed and time exactly. Initial speed differs by at most 9.4e-7 m/s and initial gap by 0.00188 m due to float32 position arithmetic. This small gap discrepancy is below the 0.02 m observation SD; it is not evidence of key misalignment.
- Local CPU reruns agree with saved HPC seed predictions within 1.02e-5 in D, consistent with small numerical/backend differences.

## What explains the apparently similar MAE but much lower rank correlation

- Deterministic IDM has mean D=1.0003 and negative signed bias -0.1120. Stochastic mean(D) rises to 1.0630 and reduces signed bias to -0.0492, while pair ordering degrades. MAE and rank correlation measure different properties.
- There is no rank compression in the stochastic predictions: their SD rises from 0.0588 to 0.0793. The measured D SD is 0.1064.
- Among 3486 pairwise comparisons, 1205 correct deterministic rankings become inverted and 329 wrong rankings are corrected. Of the 1205 new inversions, 778 cross controller types and 427 are within type.
- The nonlinear minimum is material: mean(D) exceeds D computed from the mean speed trajectory by 0.0641 on average. These quantities are not interchangeable. The latter is supplementary and does not replace the registered estimator.
- Noise persistence is long: fitted rho gives e-folding times of 29.3 s (human), 38.6 s (ACC-min), and 30.1 s (ACC-max). These residuals include model mismatch; they are not established as pure driver randomness.
- Finite Monte Carlo uncertainty is substantial: mean per-pair standard error of the twenty-seed D mean is 0.0439, maximum 0.1360. This is comparable to deterministic between-pair SD 0.0588. A 100-seed supplementary run is in progress to separate this effect from systematic changes.
- Changing initial residual to zero raises pooled Spearman only to 0.1717. It does not recover the deterministic result and is not substituted for stationary initialization.

## Per-type registered results

| Type | IDM Spearman / MAE | IDM+AR1 Spearman / MAE |
| --- | --- | --- |
| human | 0.7529 / 0.0744 | 0.3147 / 0.1158 |
| ACC-min | 0.6510 / 0.1259 | 0.3271 / 0.1201 |
| ACC-max | -0.0952 / 0.1088 | -0.0476 / 0.0892 |

## Supplementary Monte Carlo run and resume

`python -m phantomjam.diagnose_ar1 --mc-only --extra-seeds 80`

This reuses registered seeds 0..19 and adds seeds 20..99 in `Results/diagnostics/ar1/mc_supplement/`. Each new seed is saved independently. Re-running the command resumes cached seeds. Nested budgets 20/40/60/80/100, per-type metrics and conditional seed-bootstrap uncertainty are written to `mc_supplement/summary.json` when complete. Seed-bootstrap uncertainty is not the registered whole-event confidence interval.

The six focused diagnostic tests pass. This evidence supports a scientific estimator/noise-effect concern rather than an identified unit, likelihood or aggregation bug. It does not establish the ultimate cause of every rank inversion.
