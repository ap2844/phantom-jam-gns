# Stage 8 report: independent PyTorch verification

Torch (autograd) U-roll-T / V-ft-T trained on the HPC; exported weights replayed locally with the canonical numpy replay (events_v4, Stage-0 score function; n_boot=1000 / 1000 paired). Numpy references = Stage-1 U-roll and Stage-6 V-ft per-pair predictions (not refitted).

## Fits

| config_id | fits | wall_h | epochs_mean |
| --- | --- | --- | --- |
| U-roll-T | 15 | 1.264 | 58.533 |
| V-ft-T | 60 | 2.635 | 11.667 |

torch 2.14.1+cu130, GPU NVIDIA GeForce RTX 5070

## Agreement of seed-level Spearman / MAE (torch vs numpy)

within_numpy_seed_range: torch seed-mean Spearman lies inside [min,max] of the numpy seeds.

### dev

| pair | group | spearman_torch_mean | spearman_torch_min | spearman_torch_max | spearman_numpy_mean | spearman_numpy_min | spearman_numpy_max | spearman_mean_diff | within_numpy_seed_range | mae_torch_mean | mae_numpy_mean | ens_spearman_torch | ens_spearman_numpy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs U-roll(numpy) | overall | 0.819 | 0.798 | 0.843 | 0.820 | 0.795 | 0.836 | -0.001 | True | 0.0538 | 0.0540 | 0.824 | 0.831 |
| U-roll-T vs U-roll(numpy) | human | 0.782 | 0.697 | 0.818 | 0.760 | 0.673 | 0.867 | 0.022 | True | 0.0493 | 0.0478 | 0.818 | 0.782 |
| U-roll-T vs U-roll(numpy) | ACC-min | 0.798 | 0.774 | 0.813 | 0.797 | 0.779 | 0.810 | 0.002 | True | 0.0543 | 0.0548 | 0.803 | 0.800 |
| U-roll-T vs U-roll(numpy) | ACC-max | 0.741 | 0.587 | 0.839 | 0.772 | 0.671 | 0.909 | -0.031 | True | 0.0518 | 0.0513 | 0.692 | 0.741 |
| V-ft-T vs V-ft(numpy) | overall | 0.947 | 0.935 | 0.957 | 0.945 | 0.934 | 0.954 | 0.002 | True | 0.0271 | 0.0272 | 0.954 | 0.953 |
| V-ft-T vs V-ft(numpy) | human | 0.855 | 0.685 | 0.939 | 0.828 | 0.745 | 0.879 | 0.027 | True | 0.0468 | 0.0461 | 0.867 | 0.879 |
| V-ft-T vs V-ft(numpy) | ACC-min | 0.945 | 0.943 | 0.951 | 0.941 | 0.928 | 0.946 | 0.004 | True | 0.0255 | 0.0262 | 0.949 | 0.947 |
| V-ft-T vs V-ft(numpy) | ACC-max | 0.957 | 0.937 | 0.993 | 0.952 | 0.916 | 0.986 | 0.004 | True | 0.0277 | 0.0210 | 0.965 | 0.986 |

### test

| pair | group | spearman_torch_mean | spearman_torch_min | spearman_torch_max | spearman_numpy_mean | spearman_numpy_min | spearman_numpy_max | spearman_mean_diff | within_numpy_seed_range | mae_torch_mean | mae_numpy_mean | ens_spearman_torch | ens_spearman_numpy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs U-roll(numpy) | overall | 0.868 | 0.844 | 0.886 | 0.877 | 0.863 | 0.892 | -0.010 | True | 0.0431 | 0.0421 | 0.880 | 0.893 |
| U-roll-T vs U-roll(numpy) | human | 0.909 | 0.891 | 0.924 | 0.900 | 0.894 | 0.909 | 0.009 | True | 0.0329 | 0.0307 | 0.897 | 0.903 |
| U-roll-T vs U-roll(numpy) | ACC-min | 0.814 | 0.810 | 0.817 | 0.811 | 0.802 | 0.820 | 0.003 | True | 0.0415 | 0.0418 | 0.813 | 0.810 |
| U-roll-T vs U-roll(numpy) | ACC-max | 0.571 | 0.333 | 0.810 | 0.810 | 0.619 | 0.929 | -0.238 | False | 0.0759 | 0.0672 | 0.571 | 0.857 |
| V-ft-T vs V-ft(numpy) | overall | 0.907 | 0.887 | 0.919 | 0.919 | 0.901 | 0.932 | -0.012 | True | 0.0309 | 0.0291 | 0.918 | 0.929 |
| V-ft-T vs V-ft(numpy) | human | 0.856 | 0.797 | 0.909 | 0.903 | 0.868 | 0.944 | -0.047 | False | 0.0381 | 0.0295 | 0.897 | 0.924 |
| V-ft-T vs V-ft(numpy) | ACC-min | 0.866 | 0.852 | 0.880 | 0.862 | 0.833 | 0.887 | 0.004 | True | 0.0279 | 0.0285 | 0.868 | 0.871 |
| V-ft-T vs V-ft(numpy) | ACC-max | 0.876 | 0.810 | 0.952 | 0.938 | 0.881 | 0.976 | -0.062 | False | 0.0394 | 0.0328 | 0.833 | 0.976 |

## Per-pair D_hat agreement (seed-matched torch vs numpy)

| config | seed | n | pearson_Dhat | mean_abs_diff_Dhat |
| --- | --- | --- | --- | --- |
| U-roll-T | 0 | 236 | 0.988 | 0.0093 |
| U-roll-T | 1 | 236 | 0.970 | 0.0123 |
| U-roll-T | 2 | 236 | 0.975 | 0.0131 |
| U-roll-T | 3 | 236 | 0.975 | 0.0103 |
| U-roll-T | 4 | 236 | 0.894 | 0.0182 |
| U-roll-T | ensemble | 236 | 0.993 | 0.0059 |
| V-ft-T | 0 | 236 | 0.980 | 0.0126 |
| V-ft-T | 1 | 236 | 0.969 | 0.0139 |
| V-ft-T | 2 | 236 | 0.966 | 0.0168 |
| V-ft-T | 3 | 236 | 0.986 | 0.0123 |
| V-ft-T | 4 | 236 | 0.969 | 0.0156 |
| V-ft-T | ensemble | 236 | 0.991 | 0.0075 |

## Paired event bootstrap (model - comparator), ensembles

| comparison | split | comparator | spearman_model | spearman_comp | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-T vs numpy U-roll | dev | U-roll (numpy) ensemble | 0.824 | 0.831 | -0.007 | -0.030 | 0.011 | 0.0002 | -0.0011 | 0.0017 |
| U-roll-T vs numpy U-roll | test | U-roll (numpy) ensemble | 0.880 | 0.893 | -0.013 | -0.025 | -0.001 | 0.0026 | 0.0012 | 0.0040 |
| U-roll-T vs cf | test | cf_stability_mlp_unconstrained (supplied) | 0.880 | 0.879 | 0.001 | -0.019 | 0.017 | -0.0060 | -0.0104 | -0.0011 |
| V-ft-T vs numpy V-ft | dev | V-ft (numpy) ensemble | 0.954 | 0.953 | 0.001 | -0.006 | 0.007 | 0.0004 | -0.0017 | 0.0029 |
| V-ft-T vs numpy V-ft | test | V-ft (numpy) ensemble | 0.918 | 0.929 | -0.011 | -0.026 | -0.003 | 0.0024 | 0.0012 | 0.0036 |
| V-ft-T vs cf | test | cf_stability_mlp_unconstrained (supplied) | 0.918 | 0.879 | 0.039 | 0.006 | 0.060 | -0.0194 | -0.0262 | -0.0120 |
| V-ft-T vs U-roll-T | dev | U-roll-T ensemble | 0.954 | 0.824 | 0.130 | 0.065 | 0.207 | -0.0276 | -0.0378 | -0.0178 |
| V-ft-T vs U-roll-T | test | U-roll-T ensemble | 0.918 | 0.880 | 0.038 | 0.013 | 0.058 | -0.0135 | -0.0174 | -0.0093 |

