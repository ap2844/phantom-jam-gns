# Comparison table (test split, events_v4, 84 required pairs)

Scores: `evaluate.score_v2` semantics (Spearman of D_hat vs D, MAE; 95% percentile CIs from 1000 event-bootstrap resamples, seed 0, strata vehicle x setting). A missing or non-finite required prediction makes a score UNAVAILABLE (no complete-case substitution; a labelled complete-case sensitivity is in the CSV). Subhi monotone rows are canonical numpy replays of his checkpoints (float32, R2 on simulated speed).

## overall

| model | group | score_status | n_required | n_finite | n_failed | n_nonfinite | n_non_positive_gap | n_still_falling | spearman | spearman_lo | spearman_hi | mae | mae_lo | mae_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone_seed0 | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.859 | 0.782 | 0.915 | 0.053 | 0.047 | 0.059 |
| subhi_monotone_seed1 | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.845 | 0.759 | 0.906 | 0.053 | 0.046 | 0.059 |
| subhi_monotone_seed2 | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.856 | 0.771 | 0.915 | 0.053 | 0.047 | 0.059 |
| subhi_monotone_seed3 | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.843 | 0.757 | 0.905 | 0.054 | 0.047 | 0.060 |
| subhi_monotone_seed4 | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.859 | 0.789 | 0.912 | 0.053 | 0.046 | 0.058 |
| subhi_monotone_ensemble_mean5 (SECONDARY) | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.851 | 0.768 | 0.910 | 0.053 | 0.047 | 0.059 |
| baseline1_type_only (refit) | overall | available | 84 | 84 | 0 | 0 |  |  | 0.611 | 0.531 | 0.674 | 0.264 | 0.252 | 0.278 |
| baseline2_short_gap (refit) | overall | available | 84 | 84 | 0 | 0 |  |  | 0.443 | 0.316 | 0.567 | 0.208 | 0.188 | 0.231 |
| subhi_baseline3_idm (stored, Subhi simulator) | overall | available | 84 | 84 | 0 | 0 | 0 | 37 | 0.697 | 0.584 | 0.796 | 0.111 | 0.098 | 0.122 |
| subhi_baseline4_idm_ar1 (stored, Subhi simulator) | overall | available | 84 | 84 | 0 | 0 | 0 | 82 | 0.097 | -0.045 | 0.231 | 0.121 | 0.105 | 0.137 |
| subhi_idm_params_canonical_replay (float32) | overall | available | 84 | 84 | 0 | 0 | 0 | 0 | 0.771 | 0.667 | 0.842 | 0.116 | 0.104 | 0.126 |

## human

| model | group | score_status | n_required | n_finite | n_failed | n_nonfinite | n_non_positive_gap | n_still_falling | spearman | spearman_lo | spearman_hi | mae | mae_lo | mae_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone_seed0 | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.885 | 0.747 | 0.941 | 0.029 | 0.022 | 0.036 |
| subhi_monotone_seed1 | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.865 | 0.738 | 0.941 | 0.029 | 0.018 | 0.039 |
| subhi_monotone_seed2 | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.885 | 0.747 | 0.941 | 0.030 | 0.023 | 0.037 |
| subhi_monotone_seed3 | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.885 | 0.747 | 0.964 | 0.029 | 0.019 | 0.039 |
| subhi_monotone_seed4 | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.865 | 0.738 | 0.941 | 0.030 | 0.022 | 0.038 |
| subhi_monotone_ensemble_mean5 (SECONDARY) | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.865 | 0.738 | 0.941 | 0.029 | 0.021 | 0.038 |
| baseline1_type_only (refit) | human | available | 16 | 16 | 0 | 0 |  |  |  |  |  | 0.068 | 0.057 | 0.082 |
| baseline2_short_gap (refit) | human | available | 16 | 16 | 0 | 0 |  |  | 0.306 | -0.136 | 0.690 | 0.370 | 0.314 | 0.459 |
| subhi_baseline3_idm (stored, Subhi simulator) | human | available | 16 | 16 | 0 | 0 | 0 | 4 | 0.976 | 0.929 | 1.000 | 0.034 | 0.030 | 0.036 |
| subhi_baseline4_idm_ar1 (stored, Subhi simulator) | human | available | 16 | 16 | 0 | 0 | 0 | 16 | 0.747 | 0.357 | 0.901 | 0.161 | 0.136 | 0.194 |
| subhi_idm_params_canonical_replay (float32) | human | available | 16 | 16 | 0 | 0 | 0 | 0 | 0.738 | 0.458 | 0.925 | 0.072 | 0.058 | 0.087 |

## ACC-min

| model | group | score_status | n_required | n_finite | n_failed | n_nonfinite | n_non_positive_gap | n_still_falling | spearman | spearman_lo | spearman_hi | mae | mae_lo | mae_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone_seed0 | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.738 | 0.575 | 0.851 | 0.059 | 0.051 | 0.066 |
| subhi_monotone_seed1 | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.714 | 0.525 | 0.845 | 0.061 | 0.052 | 0.068 |
| subhi_monotone_seed2 | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.729 | 0.544 | 0.852 | 0.060 | 0.052 | 0.067 |
| subhi_monotone_seed3 | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.711 | 0.524 | 0.840 | 0.062 | 0.053 | 0.069 |
| subhi_monotone_seed4 | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.742 | 0.593 | 0.855 | 0.059 | 0.051 | 0.066 |
| subhi_monotone_ensemble_mean5 (SECONDARY) | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.727 | 0.540 | 0.850 | 0.060 | 0.052 | 0.067 |
| baseline1_type_only (refit) | ACC-min | available | 60 | 60 | 0 | 0 |  |  |  |  |  | 0.326 | 0.307 | 0.344 |
| baseline2_short_gap (refit) | ACC-min | available | 60 | 60 | 0 | 0 |  |  | -0.034 | -0.224 | 0.206 | 0.117 | 0.096 | 0.138 |
| subhi_baseline3_idm (stored, Subhi simulator) | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 26 | 0.539 | 0.348 | 0.719 | 0.135 | 0.118 | 0.151 |
| subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 58 | 0.281 | 0.079 | 0.501 | 0.117 | 0.097 | 0.136 |
| subhi_idm_params_canonical_replay (float32) | ACC-min | available | 60 | 60 | 0 | 0 | 0 | 0 | 0.652 | 0.490 | 0.783 | 0.128 | 0.114 | 0.142 |

## ACC-max

| model | group | score_status | n_required | n_finite | n_failed | n_nonfinite | n_non_positive_gap | n_still_falling | spearman | spearman_lo | spearman_hi | mae | mae_lo | mae_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone_seed0 | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.905 | 0.905 | 1.000 | 0.055 | 0.038 | 0.073 |
| subhi_monotone_seed1 | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.952 | 0.952 | 1.000 | 0.050 | 0.036 | 0.064 |
| subhi_monotone_seed2 | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.905 | 0.905 | 1.000 | 0.052 | 0.036 | 0.068 |
| subhi_monotone_seed3 | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.952 | 0.952 | 1.000 | 0.050 | 0.035 | 0.064 |
| subhi_monotone_seed4 | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.905 | 0.905 | 1.000 | 0.052 | 0.036 | 0.068 |
| subhi_monotone_ensemble_mean5 (SECONDARY) | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | 0.905 | 0.905 | 1.000 | 0.052 | 0.036 | 0.067 |
| baseline1_type_only (refit) | ACC-max | available | 8 | 8 | 0 | 0 |  |  |  |  |  | 0.192 | 0.176 | 0.208 |
| baseline2_short_gap (refit) | ACC-max | available | 8 | 8 | 0 | 0 |  |  | 0.786 | 0.786 | 1.000 | 0.573 | 0.558 | 0.588 |
| subhi_baseline3_idm (stored, Subhi simulator) | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 7 | 0.857 | 0.800 | 1.000 | 0.087 | 0.084 | 0.090 |
| subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 8 | 0.643 | 0.600 | 0.643 | 0.068 | 0.065 | 0.071 |
| subhi_idm_params_canonical_replay (float32) | ACC-max | available | 8 | 8 | 0 | 0 | 0 | 0 | -0.095 | -0.200 | -0.095 | 0.111 | 0.098 | 0.123 |

## Stored aggregates (NOT rerun, NOT paired)

| model | group | spearman | spearman_lo | spearman_hi | mae | mae_lo | mae_hi | n_units | n_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| siddharth_primary_monotone_seed0 (stored, not rerun) | overall | 0.843 | 0.773 | 0.900 | 0.054 | 0.048 | 0.060 | 21 | 84 |
| siddharth_primary_monotone_seed0 (stored, not rerun) | ACC-max | 0.905 | 0.905 | 1.000 | 0.040 | 0.025 | 0.054 | 2 | 8 |
| siddharth_primary_monotone_seed0 (stored, not rerun) | ACC-min | 0.733 | 0.600 | 0.841 | 0.061 | 0.054 | 0.068 | 15 | 60 |
| siddharth_primary_monotone_seed0 (stored, not rerun) | human | 0.929 | 0.747 | 0.982 | 0.036 | 0.029 | 0.044 | 4 | 16 |
| siddharth_primary_monotone_seed1 (stored, not rerun) | overall | 0.844 | 0.774 | 0.902 | 0.053 | 0.048 | 0.059 | 21 | 84 |
| siddharth_primary_monotone_seed1 (stored, not rerun) | ACC-max | 0.905 | 0.905 | 1.000 | 0.037 | 0.026 | 0.048 | 2 | 8 |
| siddharth_primary_monotone_seed1 (stored, not rerun) | ACC-min | 0.729 | 0.590 | 0.839 | 0.060 | 0.053 | 0.067 | 15 | 60 |
| siddharth_primary_monotone_seed1 (stored, not rerun) | human | 0.926 | 0.747 | 0.982 | 0.039 | 0.031 | 0.048 | 4 | 16 |
| siddharth_primary_monotone_seed2 (stored, not rerun) | overall | 0.839 | 0.766 | 0.896 | 0.052 | 0.047 | 0.058 | 21 | 84 |
| siddharth_primary_monotone_seed2 (stored, not rerun) | ACC-max | 0.905 | 0.905 | 1.000 | 0.034 | 0.025 | 0.044 | 2 | 8 |
| siddharth_primary_monotone_seed2 (stored, not rerun) | ACC-min | 0.732 | 0.593 | 0.840 | 0.059 | 0.052 | 0.065 | 15 | 60 |
| siddharth_primary_monotone_seed2 (stored, not rerun) | human | 0.909 | 0.714 | 0.970 | 0.039 | 0.031 | 0.047 | 4 | 16 |
| siddharth_primary_monotone_seed3 (stored, not rerun) | overall | 0.850 | 0.782 | 0.903 | 0.052 | 0.046 | 0.057 | 21 | 84 |
| siddharth_primary_monotone_seed3 (stored, not rerun) | ACC-max | 0.952 | 0.952 | 1.000 | 0.033 | 0.024 | 0.041 | 2 | 8 |
| siddharth_primary_monotone_seed3 (stored, not rerun) | ACC-min | 0.741 | 0.609 | 0.845 | 0.058 | 0.052 | 0.066 | 15 | 60 |
| siddharth_primary_monotone_seed3 (stored, not rerun) | human | 0.924 | 0.738 | 0.982 | 0.039 | 0.030 | 0.047 | 4 | 16 |
| siddharth_primary_monotone_seed4 (stored, not rerun) | overall | 0.838 | 0.767 | 0.894 | 0.054 | 0.048 | 0.059 | 21 | 84 |
| siddharth_primary_monotone_seed4 (stored, not rerun) | ACC-max | 0.905 | 0.905 | 1.000 | 0.037 | 0.025 | 0.049 | 2 | 8 |
| siddharth_primary_monotone_seed4 (stored, not rerun) | ACC-min | 0.733 | 0.596 | 0.841 | 0.059 | 0.053 | 0.067 | 15 | 60 |
| siddharth_primary_monotone_seed4 (stored, not rerun) | human | 0.912 | 0.738 | 0.970 | 0.040 | 0.033 | 0.048 | 4 | 16 |
| cf_stability_mlp_unconstrained (stored, not rerun) | overall | 0.879 |  |  | 0.048 |  |  |  |  |
| cf_stability_mlp_unconstrained (stored, not rerun) | ACC-max | 0.714 |  |  |  |  |  |  |  |
| cf_stability_mlp_unconstrained (stored, not rerun) | ACC-min | 0.828 |  |  |  |  |  |  |  |
| cf_stability_mlp_unconstrained (stored, not rerun) | human | 0.941 |  |  |  |  |  |  |  |

## Unconstrained cf-stability baseline: BLOCKED

Per-pair predictions are not in either archive. Place them at `Inputs\cf_baseline_predictions.json` (copy of HPC `~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json`; JSON records with event_id, pair_id, D_hat) and re-run `python -m phantomjam.stage0.run_all`; the paired bootstrap then runs automatically. The stored pooled values (Spearman 0.879, MAE 0.048, STATE.md) and per-type Spearman above are unpaired references only.

## Paired bootstrap (model - comparator), pooled

| model | comparator | status | n | Spearman diff [95% CI] | MAE diff [95% CI] |
| --- | --- | --- | --- | --- | --- |
| subhi_monotone_seed0 | baseline1_type_only (refit) | ok | 84 | +0.248 [+0.144, +0.350] | -0.2108 [-0.2307, -0.1945] |
| subhi_monotone_seed0 | baseline2_short_gap (refit) | ok | 84 | +0.416 [+0.272, +0.563] | -0.1554 [-0.1787, -0.1348] |
| subhi_monotone_seed0 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.162 [+0.071, +0.272] | -0.0584 [-0.0678, -0.0476] |
| subhi_monotone_seed0 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.762 [+0.621, +0.904] | -0.0676 [-0.0826, -0.0536] |
| subhi_monotone_seed0 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.088 [+0.025, +0.176] | -0.0628 [-0.0707, -0.0544] |
| subhi_monotone_seed0 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |
| subhi_monotone_seed1 | baseline1_type_only (refit) | ok | 84 | +0.234 [+0.119, +0.347] | -0.2104 [-0.2303, -0.1942] |
| subhi_monotone_seed1 | baseline2_short_gap (refit) | ok | 84 | +0.402 [+0.250, +0.555] | -0.1550 [-0.1781, -0.1342] |
| subhi_monotone_seed1 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.148 [+0.046, +0.267] | -0.0580 [-0.0668, -0.0475] |
| subhi_monotone_seed1 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.748 [+0.604, +0.896] | -0.0672 [-0.0821, -0.0537] |
| subhi_monotone_seed1 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.074 [+0.005, +0.169] | -0.0624 [-0.0702, -0.0545] |
| subhi_monotone_seed1 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |
| subhi_monotone_seed2 | baseline1_type_only (refit) | ok | 84 | +0.245 [+0.133, +0.348] | -0.2105 [-0.2306, -0.1940] |
| subhi_monotone_seed2 | baseline2_short_gap (refit) | ok | 84 | +0.413 [+0.259, +0.563] | -0.1551 [-0.1784, -0.1343] |
| subhi_monotone_seed2 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.159 [+0.066, +0.271] | -0.0580 [-0.0673, -0.0475] |
| subhi_monotone_seed2 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.759 [+0.614, +0.905] | -0.0673 [-0.0822, -0.0533] |
| subhi_monotone_seed2 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.085 [+0.019, +0.172] | -0.0624 [-0.0703, -0.0544] |
| subhi_monotone_seed2 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |
| subhi_monotone_seed3 | baseline1_type_only (refit) | ok | 84 | +0.232 [+0.120, +0.345] | -0.2096 [-0.2300, -0.1933] |
| subhi_monotone_seed3 | baseline2_short_gap (refit) | ok | 84 | +0.400 [+0.245, +0.555] | -0.1542 [-0.1779, -0.1333] |
| subhi_monotone_seed3 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.146 [+0.046, +0.266] | -0.0571 [-0.0661, -0.0466] |
| subhi_monotone_seed3 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.746 [+0.599, +0.899] | -0.0664 [-0.0814, -0.0527] |
| subhi_monotone_seed3 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.072 [+0.003, +0.168] | -0.0616 [-0.0695, -0.0534] |
| subhi_monotone_seed3 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |
| subhi_monotone_seed4 | baseline1_type_only (refit) | ok | 84 | +0.248 [+0.153, +0.347] | -0.2111 [-0.2308, -0.1951] |
| subhi_monotone_seed4 | baseline2_short_gap (refit) | ok | 84 | +0.416 [+0.271, +0.559] | -0.1557 [-0.1789, -0.1352] |
| subhi_monotone_seed4 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.162 [+0.074, +0.272] | -0.0587 [-0.0675, -0.0480] |
| subhi_monotone_seed4 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.762 [+0.624, +0.905] | -0.0680 [-0.0826, -0.0543] |
| subhi_monotone_seed4 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.088 [+0.028, +0.176] | -0.0631 [-0.0709, -0.0549] |
| subhi_monotone_seed4 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |
| subhi_monotone_ensemble_mean5 | baseline1_type_only (refit) | ok | 84 | +0.240 [+0.131, +0.346] | -0.2105 [-0.2304, -0.1944] |
| subhi_monotone_ensemble_mean5 | baseline2_short_gap (refit) | ok | 84 | +0.408 [+0.256, +0.558] | -0.1551 [-0.1784, -0.1344] |
| subhi_monotone_ensemble_mean5 | subhi_baseline3_idm (stored, Subhi simulator) | ok | 84 | +0.155 [+0.061, +0.271] | -0.0581 [-0.0671, -0.0474] |
| subhi_monotone_ensemble_mean5 | subhi_baseline4_idm_ar1 (stored, Subhi simulator) | ok | 84 | +0.755 [+0.606, +0.904] | -0.0673 [-0.0823, -0.0536] |
| subhi_monotone_ensemble_mean5 | subhi_idm_params_canonical_replay (float32) | ok | 84 | +0.081 [+0.014, +0.169] | -0.0625 [-0.0703, -0.0543] |
| subhi_monotone_ensemble_mean5 | cf_stability_mlp_unconstrained | BLOCKED | | per-pair predictions are not in the archives (Results/runs i | |

Per-controller paired results: `paired_bootstrap.json`.
