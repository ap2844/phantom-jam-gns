# Statistical extension of the target-correction and monotonicity audits

## Scope and statistical unit

This report evaluates saved five-seed ensemble predictions on the historical
AstaZero test cohort. There are 84 scored follower-leader pairs nested in 21
events from four runs. Pairs, trajectory rows, events from the same run, and
the five training seeds are not independent experimental replicates. The
analysis therefore uses a run as the candidate independent unit (`n = 4`).
Seeds describe fitted-model consistency only.

The main calculations enumerate all `2^4 = 16` swaps of the two model labels
within whole runs. This is the appropriate paired randomization reference only
under the sharp within-run exchangeability null: under the null, swapping the
two saved model predictions within a run has the same distribution. This is a
strong modelling assumption here, because the model arms were trained rather
than randomly assigned to runs and the four selected test runs differ in
controller mix and size. The p-values are exact conditional values for that
reference distribution, not design-based randomized-trial p-values.

The two hypotheses below were specified before this calculation. They form one
family and use Holm adjustment. The final-checkpoint and MAE calculations are
secondary sensitivity analyses and are not included in this two-hypothesis
family. Exact p-values are counted directly from the enumerated null values;
no p-value is derived from a bootstrap interval.

## GNS-style target correction

The primary target-correction analysis uses the Stage 10 selected checkpoint,
with the same-input `N-corr` versus `N-plain` five-seed ensembles. The effect
is the mean paired shift in predicted amplification,
`mean(Dhat_corr - Dhat_plain)`. Equivalently, it is the difference in signed
amplification bias because observed `D` cancels. Negative values mean that the
corrected model predicts less finite-event amplification.

* Null hypothesis: within each test run, `N-corr` and `N-plain` are
  exchangeable and the run-weighted mean signed prediction shift is zero.
* Two-sided alternative: the correction changes the signed prediction shift.
* Test: exact paired whole-run label-swap test, recomputing the pair-weighted
  statistic after each of 16 whole-run swaps.
* Independent unit: test run, `n = 4`. The 84 pairs and 21 events are retained
  inside their recorded run when a label is swapped.

| Checkpoint and endpoint | Effect estimate | Per-run effects | Exact two-sided p | Exact one-sided p for observed direction | Whole-run bootstrap 95% percentile range | Reject at .05? |
|---|---:|---|---:|---:|---:|---|
| Selected signed prediction shift, corr minus plain | -0.1058 D units | -0.0183, -0.0678, -0.0925, -0.1493 | .125 | .0625 | [-.1432, -.0348] | No |
| Final signed prediction shift, corr minus plain | -0.0405 D units | -0.0578, -0.0739, -0.0474, -0.0255 | .125 | .0625 | [-.0633, -.0283] | No |
| Selected MAE change, corr minus plain | +0.0824 D units | +.0032, -.0032, +.0742, +.1298 | .250 | .125 | [.0011, .1222] | No |
| Final MAE change, corr minus plain | +0.0215 D units | +.0059, -.0063, +.0464, +.0231 | .250 | .125 | [.0018, .0363] | No |

All five fitted seeds show the selected negative signed shift, from -.1130 to
-.0985, and the final negative signed shift, from -.0565 to -.0204. They also
all show larger MAE for correction at both checkpoints. Those seeds share the
same historical cohort and training data, so this is consistency across model
fits, not `n = 5` independent evidence.

The selected-checkpoint primary p is `.125`, and its Holm-adjusted p across
the two primary hypotheses is `.250`. The result is directionally uniform over
the four runs but does not reject at alpha .05. With four clusters, the
smallest possible two-sided p from this exact test is `.125`.

The original fixed-budget Pass 2 also concerns GNS-style target correction,
but its archive retains aggregate seed summaries rather than event-level or
run-level predictions. A cluster-level p-value and confidence interval cannot
be calculated from those summaries. Its preregistered threshold verdict remains
a separate descriptive pass and is not converted into a p-value.

## Hard monotonicity

The primary monotonicity analysis uses the Stage 1 selected five-seed ensemble,
comparing `U-roll` with `M-roll`. The statistic is pooled Spearman-rho gain,
`rho(D, Dhat_U) - rho(D, Dhat_M)`, recomputed after every whole-run label swap.

* Null hypothesis: within each test run, U-roll and M-roll predictions are
  exchangeable, so the pooled Spearman gain is zero under the label-swap
  reference.
* Two-sided alternative: removing the hard monotonicity implementation changes
  pooled Spearman correlation.
* Test: exact paired whole-run label-swap test over 16 assignments.
* Independent unit: test run, `n = 4`, containing 84 pairs and 21 events.

| Endpoint | Effect estimate | Per-run effects | Exact two-sided p | Exact one-sided p for observed direction | Conditional event-bootstrap 95% interval | Reject at .05? |
|---|---:|---|---:|---:|---:|---|
| Pooled Spearman gain, U minus M | +.0370 | +.0382, -.0952, +.0912, +.0970 | .250 | .125 | [.007, .070] | No |
| MAE reduction, M minus U | +.0134 D units | -.00001, +.00069, +.00687, +.02304 | .250 | .125 | [.0092, .0176] | No |

Every seed has positive pooled Spearman gain, from +.0067 to +.0323, and MAE
reduction, from +.0086 to +.0125. Again, seeds are repeated model fits on the
same cohort and do not increase the inferential sample size. The primary
Spearman p is `.250`, and its Holm-adjusted p across the two primary hypotheses
is `.250`. It does not reject at alpha .05.

## Confidence intervals and resampling decisions

The target-correction intervals resample whole runs (4,999 draws in
`audit_noise_replay.json`, under `run_id`). The hard-monotonicity intervals
resample whole events. Both are descriptive sensitivity intervals. Four runs
and recurring vehicles limit nominal 95% coverage for new AstaZero runs.

I did not calculate an event-level sign-flip p-value. It would treat events as
independent while several share a run and vehicle, producing a more favorable
but unjustified nominal sample size. I also did not report a null-centred
bootstrap p-value. With only four heterogeneous clusters, resampling centred
run effects with replacement cannot supply a calibrated null distribution
without assumptions stronger than the already explicit exchangeability
assumption. The exact enumeration is transparent and has the least additional
modelling burden.

There is no defensible conventional 95% confidence interval for a population
of future runs from these four previously selected runs without a sampling
model for run selection and dependence. The conditional event intervals above
are therefore labelled as such rather than presented as confirmatory run-level
intervals.

## Limits and interpretation

Both experiments reused a historical test set that had been viewed in earlier
project phases. The Stage 10 correction result also has large clean-validation
fit differences between corrected and plain arms. The Stage 1 comparison
changes hard sign constraints along with initialization and weight
parameterization. The p-values test prediction-label exchangeability of the
archived paired outputs, not either proposed learning or derivative mechanism.

The run-level evidence supports observed direction and model-fit consistency.
It cannot establish conventional statistical significance at alpha .05. A
preregistered comparison on additional unseen runs and vehicle orders remains
the experiment that can provide an adequately powered run-level test.

## Reproduction

Run `py outputs/paired_cluster_tests.py work/constraint/DL --output
outputs/paired_cluster_tests.json` from the workspace. The calculation reads
the archived Stage 10 and Stage 1 five-seed ensemble and per-seed prediction
files. Source inputs are under
`work/constraint/DL/work/Results/stage10/I5/predictions/`,
`work/constraint/DL/work/Results/stage1/predictions/`, and
`work/constraint/DL/work/Data/processed/astazero/events_v4.parquet`.
