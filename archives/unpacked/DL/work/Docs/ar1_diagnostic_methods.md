# Supplementary IDM + AR(1) diagnostic

Run `python -m phantomjam.diagnose_ar1`. Results go to `Results/diagnostics/ar1`.
This audit does not change the registered baseline, its fits or its twenty prediction seeds.

Each saved seed must have the complete unique `(event_id, pair_id)` key set. Rows are explicitly
aligned before recomputing the arithmetic mean of separately measured D. The saved mean and SD
are checked. The original row order is also checked because the baseline used positional stacking.

The saved stationary sigma is converted to innovation SD by sigma * sqrt(1-rho²). Training
likelihoods are recomputed with initial Pvv = .02² and Pxi = sigma², and selected complete chunks
are compared with the independent dense filter. No observation at t0 contributes likelihood.

All twenty registered trajectories are replayed and compared with saved predictions. Initial
speed/gap, direct-leader speed and time grid are checked against recorded inputs. The same
random innovations are reused for an explicitly supplementary xi0=0 sensitivity; the registered
replay draws xi0 from its stationary distribution.

The audit reports pooled and per-type Spearman, MAE, signed bias, ranges, spread and pairwise
rank inversions. It also measures D from the pointwise mean of twenty follower-speed trajectories.
This last quantity is diagnostic, not the registered baseline: averaging and finding a trajectory
minimum do not commute. Rank-change examples are the twenty largest absolute rank changes,
selected mechanically. Monte Carlo standard errors describe finite-seed uncertainty per pair.

Optional `--extra-seeds N` adds up to 100 supplementary seeds, starting at20. The registered
twenty-seed result remains reported unchanged. An analytic free-integrated acceleration-noise
variance is supplied only to characterize noise magnitude; it omits car-following feedback and
must not be interpreted as an actual closed-loop rollout variance or string-stability margin.
