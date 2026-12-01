# Stage 8 report: independent PyTorch verification

Torch (autograd) U-roll-T / V-ft-T trained on the HPC; exported weights replayed locally with the canonical numpy replay (events_v4, Stage-0 score function; n_boot=1000 / 1000 paired). Numpy references = Stage-1 U-roll and Stage-6 V-ft per-pair predictions (not refitted).

## Fits

| config_id | fits | wall_h | epochs_mean |
| --- | --- | --- | --- |
| U-roll-T | 15 | 2.385 | 51.800 |
| V-ft-T | 60 | 1.884 | 10.617 |

torch 2.13.0+cu130, GPU NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb

## Agreement of seed-level Spearman / MAE (torch vs numpy)

within_numpy_seed_range: torch seed-mean Spearman lies inside [min,max] of the numpy seeds.

### dev

| pair | group | spearman_torch_mean | spearman_torch_min | spearman_torch_max | spearman_numpy_mean | spearman_numpy_min | spearman_numpy_max | spearman_mean_diff | within_numpy_seed_range | mae_torch_mean | mae_numpy_mean | ens_spearman_torch | ens_spearman_numpy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs U-roll(numpy) | overall | 0.816 | 0.808 | 0.823 | 0.820 | 0.795 | 0.836 | -0.003 | True | 0.0548 | 0.0540 | 0.823 | 0.831 |
| U-roll-T vs U-roll(numpy) | human | 0.811 | 0.758 | 0.842 | 0.760 | 0.673 | 0.867 | 0.051 | True | 0.0488 | 0.0478 | 0.818 | 0.782 |
| U-roll-T vs U-roll(numpy) | ACC-min | 0.791 | 0.769 | 0.807 | 0.797 | 0.779 | 0.810 | -0.005 | True | 0.0557 | 0.0548 | 0.793 | 0.800 |
| U-roll-T vs U-roll(numpy) | ACC-max | 0.736 | 0.552 | 0.832 | 0.772 | 0.671 | 0.909 | -0.036 | True | 0.0492 | 0.0513 | 0.762 | 0.741 |
| V-ft-T vs V-ft(numpy) | overall | 0.944 | 0.933 | 0.954 | 0.945 | 0.934 | 0.954 | -0.001 | True | 0.0278 | 0.0272 | 0.951 | 0.953 |
| V-ft-T vs V-ft(numpy) | human | 0.862 | 0.745 | 0.915 | 0.828 | 0.745 | 0.879 | 0.034 | True | 0.0463 | 0.0461 | 0.891 | 0.879 |
| V-ft-T vs V-ft(numpy) | ACC-min | 0.939 | 0.921 | 0.947 | 0.941 | 0.928 | 0.946 | -0.002 | True | 0.0265 | 0.0262 | 0.946 | 0.947 |
| V-ft-T vs V-ft(numpy) | ACC-max | 0.929 | 0.874 | 0.986 | 0.952 | 0.916 | 0.986 | -0.024 | True | 0.0260 | 0.0210 | 0.965 | 0.986 |

### test

| pair | group | spearman_torch_mean | spearman_torch_min | spearman_torch_max | spearman_numpy_mean | spearman_numpy_min | spearman_numpy_max | spearman_mean_diff | within_numpy_seed_range | mae_torch_mean | mae_numpy_mean | ens_spearman_torch | ens_spearman_numpy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs U-roll(numpy) | overall | 0.865 | 0.832 | 0.889 | 0.877 | 0.863 | 0.892 | -0.012 | True | 0.0431 | 0.0421 | 0.884 | 0.893 |
| U-roll-T vs U-roll(numpy) | human | 0.912 | 0.897 | 0.924 | 0.900 | 0.894 | 0.909 | 0.012 | False | 0.0328 | 0.0307 | 0.912 | 0.903 |
| U-roll-T vs U-roll(numpy) | ACC-min | 0.804 | 0.797 | 0.808 | 0.811 | 0.802 | 0.820 | -0.007 | True | 0.0427 | 0.0418 | 0.810 | 0.810 |
| U-roll-T vs U-roll(numpy) | ACC-max | 0.676 | 0.452 | 0.905 | 0.810 | 0.619 | 0.929 | -0.133 | True | 0.0672 | 0.0672 | 0.810 | 0.857 |
| V-ft-T vs V-ft(numpy) | overall | 0.901 | 0.880 | 0.916 | 0.919 | 0.901 | 0.932 | -0.018 | True | 0.0322 | 0.0291 | 0.915 | 0.929 |
| V-ft-T vs V-ft(numpy) | human | 0.875 | 0.782 | 0.909 | 0.903 | 0.868 | 0.944 | -0.028 | True | 0.0391 | 0.0295 | 0.879 | 0.924 |
| V-ft-T vs V-ft(numpy) | ACC-min | 0.849 | 0.839 | 0.857 | 0.862 | 0.833 | 0.887 | -0.013 | True | 0.0291 | 0.0285 | 0.860 | 0.871 |
| V-ft-T vs V-ft(numpy) | ACC-max | 0.838 | 0.667 | 0.976 | 0.938 | 0.881 | 0.976 | -0.100 | False | 0.0416 | 0.0328 | 0.881 | 0.976 |

## Per-pair D_hat agreement (seed-matched torch vs numpy)

| config | seed | n | pearson_Dhat | mean_abs_diff_Dhat |
| --- | --- | --- | --- | --- |
| U-roll-T | 0 | 236 | 0.961 | 0.0136 |
| U-roll-T | 1 | 236 | 0.987 | 0.0103 |
| U-roll-T | 2 | 236 | 0.968 | 0.0154 |
| U-roll-T | 3 | 236 | 0.955 | 0.0127 |
| U-roll-T | 4 | 236 | 0.910 | 0.0145 |
| U-roll-T | ensemble | 236 | 0.995 | 0.0052 |
| V-ft-T | 0 | 236 | 0.979 | 0.0153 |
| V-ft-T | 1 | 236 | 0.983 | 0.0121 |
| V-ft-T | 2 | 236 | 0.983 | 0.0145 |
| V-ft-T | 3 | 236 | 0.976 | 0.0161 |
| V-ft-T | 4 | 236 | 0.975 | 0.0153 |
| V-ft-T | ensemble | 236 | 0.996 | 0.0061 |

## Paired event bootstrap (model - comparator), ensembles

| comparison | split | comparator | spearman_model | spearman_comp | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs numpy U-roll | dev | U-roll (numpy) ensemble | 0.823 | 0.831 | -0.008 | -0.026 | 0.004 | 0.0008 | -0.0003 | 0.0024 |
| U-roll-T vs numpy U-roll | test | U-roll (numpy) ensemble | 0.884 | 0.893 | -0.009 | -0.020 | 0.000 | 0.0022 | 0.0008 | 0.0035 |
| U-roll-T vs cf | test | cf_stability_mlp_unconstrained (supplied) | 0.884 | 0.879 | 0.005 | -0.014 | 0.019 | -0.0064 | -0.0106 | -0.0019 |
| V-ft-T vs numpy V-ft | dev | V-ft (numpy) ensemble | 0.951 | 0.953 | -0.002 | -0.009 | 0.003 | 0.0001 | -0.0008 | 0.0009 |
| V-ft-T vs numpy V-ft | test | V-ft (numpy) ensemble | 0.915 | 0.929 | -0.014 | -0.029 | -0.005 | 0.0041 | 0.0023 | 0.0060 |
| V-ft-T vs cf | test | cf_stability_mlp_unconstrained (supplied) | 0.915 | 0.879 | 0.036 | 0.004 | 0.059 | -0.0177 | -0.0246 | -0.0106 |
| V-ft-T vs U-roll-T | dev | U-roll-T ensemble | 0.951 | 0.823 | 0.128 | 0.063 | 0.208 | -0.0286 | -0.0399 | -0.0178 |
| V-ft-T vs U-roll-T | test | U-roll-T ensemble | 0.915 | 0.884 | 0.030 | 0.004 | 0.057 | -0.0113 | -0.0164 | -0.0066 |

