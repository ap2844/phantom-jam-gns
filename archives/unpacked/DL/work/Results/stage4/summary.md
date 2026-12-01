# Stage 4 summary (C1 event loss + D1 leave-one-run-out CV)

Config: `Configs/stage4/candidates.toml`. Canonical numpy replay (events_v4), Stage-0 score function, n_boot=1000 / 1000 (paired). Splits: train, val, dev, test; `cvdev` = out-of-fold dev (fold table: `cv/fold_table.csv`; human and ACC-max use blocked leave-one-event-out, see folds.py).
With lambda_D > 0 the dev events are TRAINING TARGETS: use `cvdev` (not `dev`) for model selection.

## Seed-mean of per-seed scores, split = dev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.876 | 0.851 | 0.895 | 0.0464 | 0.880 | 0.0456 |
| U-roll-D0.3 | 5 | 0.851 | 0.836 | 0.866 | 0.0505 | 0.856 | 0.0497 |
| U-roll-D3 | 5 | 0.886 | 0.865 | 0.907 | 0.0453 | 0.890 | 0.0440 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.920 | 0.891 | 0.939 | 0.0355 | 0.915 | 0.0345 |
| U-roll-D0.3 | 5 | 0.794 | 0.745 | 0.842 | 0.0451 | 0.806 | 0.0431 |
| U-roll-D3 | 5 | 0.903 | 0.758 | 0.964 | 0.0406 | 0.939 | 0.0305 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.840 | 0.815 | 0.863 | 0.0495 | 0.840 | 0.0487 |
| U-roll-D0.3 | 5 | 0.814 | 0.800 | 0.829 | 0.0527 | 0.817 | 0.0520 |
| U-roll-D3 | 5 | 0.858 | 0.830 | 0.880 | 0.0471 | 0.859 | 0.0464 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.978 | 0.944 | 1.000 | 0.0227 | 0.993 | 0.0213 |
| U-roll-D0.3 | 5 | 0.964 | 0.944 | 0.986 | 0.0313 | 0.986 | 0.0306 |
| U-roll-D3 | 5 | 0.979 | 0.965 | 0.993 | 0.0303 | 0.979 | 0.0295 |

## Seed-mean of per-seed scores, split = cvdev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll | 5 | 0.740 | 0.705 | 0.784 | 0.0638 | 0.735 | 0.0634 |
| U-roll-D1 | 5 | 0.810 | 0.798 | 0.815 | 0.0588 | 0.819 | 0.0579 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll | 5 | 0.724 | 0.685 | 0.818 | 0.0499 | 0.758 | 0.0490 |
| U-roll-D1 | 5 | 0.731 | 0.588 | 0.879 | 0.0477 | 0.842 | 0.0471 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll | 5 | 0.775 | 0.760 | 0.810 | 0.0595 | 0.782 | 0.0592 |
| U-roll-D1 | 5 | 0.782 | 0.768 | 0.797 | 0.0600 | 0.786 | 0.0596 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll | 5 | 0.189 | -0.098 | 0.650 | 0.1218 | 0.042 | 0.1207 |
| U-roll-D1 | 5 | 0.706 | 0.462 | 0.881 | 0.0555 | 0.755 | 0.0479 |

## Seed-mean of per-seed scores, split = test

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.891 | 0.870 | 0.901 | 0.0403 | 0.898 | 0.0389 |
| U-roll-D0.3 | 5 | 0.886 | 0.878 | 0.894 | 0.0421 | 0.886 | 0.0410 |
| U-roll-D3 | 5 | 0.890 | 0.859 | 0.907 | 0.0399 | 0.898 | 0.0378 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.884 | 0.865 | 0.921 | 0.0370 | 0.906 | 0.0359 |
| U-roll-D0.3 | 5 | 0.882 | 0.871 | 0.894 | 0.0345 | 0.879 | 0.0333 |
| U-roll-D3 | 5 | 0.904 | 0.894 | 0.915 | 0.0356 | 0.924 | 0.0290 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.819 | 0.806 | 0.832 | 0.0414 | 0.824 | 0.0400 |
| U-roll-D0.3 | 5 | 0.811 | 0.799 | 0.827 | 0.0433 | 0.809 | 0.0424 |
| U-roll-D3 | 5 | 0.815 | 0.804 | 0.826 | 0.0404 | 0.816 | 0.0393 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 5 | 0.914 | 0.833 | 0.976 | 0.0386 | 0.952 | 0.0371 |
| U-roll-D0.3 | 5 | 0.876 | 0.833 | 0.905 | 0.0489 | 0.857 | 0.0463 |
| U-roll-D3 | 5 | 0.952 | 0.929 | 0.976 | 0.0446 | 0.976 | 0.0439 |

## Paired bootstrap, pooled (model - comparator)

| model_config | seed | comparator | split | n_pairs | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-roll-D1 | 0 | stage1:U-roll seed0 | dev | 150 | 0.079 | 0.037 | 0.129 | -0.0092 | -0.0137 | -0.0047 |
| U-roll-D1 | 0 | stage1:U-roll seed0 | test | 84 | 0.010 | -0.010 | 0.037 | -0.0037 | -0.0068 | -0.0007 |
| U-roll-D1 | 1 | stage1:U-roll seed1 | dev | 150 | 0.061 | 0.030 | 0.100 | -0.0095 | -0.0151 | -0.0048 |
| U-roll-D1 | 1 | stage1:U-roll seed1 | test | 84 | 0.020 | 0.002 | 0.041 | -0.0029 | -0.0052 | -0.0004 |
| U-roll-D1 | 2 | stage1:U-roll seed2 | dev | 150 | 0.056 | 0.030 | 0.087 | -0.0082 | -0.0116 | -0.0046 |
| U-roll-D1 | 2 | stage1:U-roll seed2 | test | 84 | 0.038 | 0.018 | 0.064 | -0.0050 | -0.0077 | -0.0024 |
| U-roll-D1 | 3 | stage1:U-roll seed3 | dev | 150 | 0.056 | 0.029 | 0.085 | -0.0087 | -0.0128 | -0.0048 |
| U-roll-D1 | 3 | stage1:U-roll seed3 | test | 84 | 0.021 | 0.000 | 0.040 | -0.0026 | -0.0048 | -0.0002 |
| U-roll-D1 | 4 | stage1:U-roll seed4 | dev | 150 | 0.031 | -0.002 | 0.073 | -0.0026 | -0.0074 | +0.0017 |
| U-roll-D1 | 4 | stage1:U-roll seed4 | test | 84 | -0.022 | -0.066 | 0.011 | +0.0051 | -0.0014 | +0.0112 |
| U-roll-D1 | ensemble | stage1:U-roll ensemble | dev | 150 | 0.049 | 0.024 | 0.078 | -0.0073 | -0.0111 | -0.0037 |
| U-roll-D1 | ensemble | stage1:U-roll ensemble | test | 84 | 0.005 | -0.020 | 0.028 | -0.0009 | -0.0036 | +0.0020 |
| U-roll-D0.3 | 0 | stage1:U-roll seed0 | dev | 150 | 0.063 | 0.025 | 0.106 | -0.0059 | -0.0096 | -0.0024 |
| U-roll-D0.3 | 0 | stage1:U-roll seed0 | test | 84 | -0.006 | -0.025 | 0.012 | -0.0006 | -0.0036 | +0.0026 |
| U-roll-D0.3 | 1 | stage1:U-roll seed1 | dev | 150 | 0.032 | 0.010 | 0.056 | -0.0062 | -0.0097 | -0.0030 |
| U-roll-D0.3 | 1 | stage1:U-roll seed1 | test | 84 | 0.011 | -0.008 | 0.029 | -0.0022 | -0.0044 | +0.0000 |
| U-roll-D0.3 | 2 | stage1:U-roll seed2 | dev | 150 | 0.033 | 0.012 | 0.058 | -0.0039 | -0.0067 | -0.0012 |
| U-roll-D0.3 | 2 | stage1:U-roll seed2 | test | 84 | 0.028 | 0.005 | 0.051 | -0.0007 | -0.0038 | +0.0020 |
| U-roll-D0.3 | 3 | stage1:U-roll seed3 | dev | 150 | -0.001 | -0.021 | 0.020 | +0.0019 | -0.0005 | +0.0044 |
| U-roll-D0.3 | 3 | stage1:U-roll seed3 | test | 84 | 0.007 | -0.018 | 0.027 | +0.0050 | +0.0002 | +0.0096 |
| U-roll-D0.3 | 4 | stage1:U-roll seed4 | dev | 150 | 0.032 | -0.004 | 0.078 | -0.0037 | -0.0094 | +0.0007 |
| U-roll-D0.3 | 4 | stage1:U-roll seed4 | test | 84 | 0.003 | -0.021 | 0.028 | -0.0013 | -0.0071 | +0.0044 |
| U-roll-D0.3 | ensemble | stage1:U-roll ensemble | dev | 150 | 0.025 | 0.009 | 0.042 | -0.0031 | -0.0054 | -0.0011 |
| U-roll-D0.3 | ensemble | stage1:U-roll ensemble | test | 84 | -0.007 | -0.019 | 0.004 | +0.0012 | -0.0004 | +0.0028 |
| U-roll-D3 | 0 | stage1:U-roll seed0 | dev | 150 | 0.090 | 0.044 | 0.145 | -0.0103 | -0.0154 | -0.0054 |
| U-roll-D3 | 0 | stage1:U-roll seed0 | test | 84 | 0.005 | -0.024 | 0.035 | -0.0028 | -0.0066 | +0.0011 |
| U-roll-D3 | 1 | stage1:U-roll seed1 | dev | 150 | 0.074 | 0.039 | 0.117 | -0.0129 | -0.0188 | -0.0077 |
| U-roll-D3 | 1 | stage1:U-roll seed1 | test | 84 | 0.028 | 0.009 | 0.050 | -0.0053 | -0.0078 | -0.0030 |
| U-roll-D3 | 2 | stage1:U-roll seed2 | dev | 150 | 0.070 | 0.036 | 0.111 | -0.0102 | -0.0148 | -0.0060 |
| U-roll-D3 | 2 | stage1:U-roll seed2 | test | 84 | 0.030 | 0.003 | 0.061 | -0.0065 | -0.0108 | -0.0022 |
| U-roll-D3 | 3 | stage1:U-roll seed3 | dev | 150 | 0.051 | 0.016 | 0.093 | -0.0067 | -0.0116 | -0.0019 |
| U-roll-D3 | 3 | stage1:U-roll seed3 | test | 84 | -0.016 | -0.040 | 0.009 | +0.0008 | -0.0019 | +0.0036 |
| U-roll-D3 | 4 | stage1:U-roll seed4 | dev | 150 | 0.045 | 0.001 | 0.096 | -0.0034 | -0.0090 | +0.0017 |
| U-roll-D3 | 4 | stage1:U-roll seed4 | test | 84 | 0.015 | -0.011 | 0.042 | +0.0029 | -0.0035 | +0.0086 |
| U-roll-D3 | ensemble | stage1:U-roll ensemble | dev | 150 | 0.059 | 0.026 | 0.099 | -0.0089 | -0.0134 | -0.0047 |
| U-roll-D3 | ensemble | stage1:U-roll ensemble | test | 84 | 0.005 | -0.019 | 0.029 | -0.0020 | -0.0050 | +0.0009 |
| U-roll-D1 | 0 | U-roll CV-dev seed0 | cvdev | 150 | 0.031 | -0.008 | 0.080 | -0.0036 | -0.0082 | -0.0002 |
| U-roll-D1 | 1 | U-roll CV-dev seed1 | cvdev | 150 | 0.067 | -0.077 | 0.250 | -0.0034 | -0.0271 | +0.0120 |
| U-roll-D1 | 2 | U-roll CV-dev seed2 | cvdev | 150 | 0.064 | -0.016 | 0.160 | -0.0036 | -0.0098 | +0.0015 |
| U-roll-D1 | 3 | U-roll CV-dev seed3 | cvdev | 150 | 0.110 | -0.002 | 0.257 | -0.0089 | -0.0194 | -0.0005 |
| U-roll-D1 | 4 | U-roll CV-dev seed4 | cvdev | 150 | 0.081 | 0.002 | 0.189 | -0.0058 | -0.0122 | -0.0007 |
| U-roll-D1 | ensemble | U-roll CV-dev ensemble | cvdev | 150 | 0.084 | -0.019 | 0.226 | -0.0056 | -0.0177 | +0.0015 |
