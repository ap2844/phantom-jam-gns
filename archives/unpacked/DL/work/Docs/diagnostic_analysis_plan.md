# Supplementary scientific diagnosis (27Nov2026)

Requested after the pilot showed first-epoch corrected checkpoints and non-positive
gaps. None of these analyses changes frozen events, labels, splits, Pass1 or Pass2.
Results from the early-stopped pilot and fixed100epoch grid remain separate.

1. Inspect exact seeded initialization, validation-selected and final models on
fixed TRAIN/VAL samples: clean/corrupted objectives, prediction/target variances,
gradient norms, tanh saturation and all three physical derivatives. Historical
activations were not recorded every epoch; do not invent them. Bestepoch0 means
after the first completed optimization epoch, not untouched initialization.
2. Retain all84test-pair predictions, including non-positive gaps and failures.
Report per-pair, event and60second-window collision counts/rates separately from
finite numerical completion. Rates always show denominators.
3. Supplementary matched-fit comparison: same seed and noise level, corrected vs
plain. A fit match requires max/min ACC-min clean-validation MSE <=1.25. A second
descriptive match also requires max/min closed-loop test speed RMSE <=1.25.
These25%calipers are fixed before this analysis; report every unmatched comparison.
The latter conditions on a test outcome and is descriptive, not independent
confirmation or a basis for selecting models/alpha. Empty overlap is a limitation,
not evidence that bias persists at equivalent accuracy.
4. Show each model's own supported equilibria and intersection of supported speed
bins across zero/plain/corrected/partial for the same seed/eta/controller. Equilibrium
gaps may still differ; common speeds are not identical physical states. Report
absent intersections explicitly. Also report global intersections, even if empty.
5. Audit registered20seed IDM-AR1 arithmetic and event keys. Keep any zero-initial
state, extra-seed or averaging-order sensitivities separate; never replace its
registered prediction silently. Low MAE and low rank correlation can coexist.
6. Evaluate60second numerical health for both selected and final checkpoints of
all arms on the same contiguous recorded test windows. Compare finite completion,
collision-free completion and trajectory errors; finite completion alone cannot
establish that noise improved robustness.

The neural C2 known-ground-truth experiment remains pending explicit approval;
synthetic results, if approved, will never replace primary real-data evidence.
Conclusions must state evidence against the hypothesis and degradation/selection
confounds at least as clearly as numerical evidence supporting it.
