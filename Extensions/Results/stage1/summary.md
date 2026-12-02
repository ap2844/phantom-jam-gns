# Stage 1 summary

Config: `Configs/stage1/ablation.toml`. Canonical numpy replay (events_v4), Stage-0 score function, n_boot=1000 (CIs) / 1000 (paired). Splits: train, val, dev = train+val pooled (model-selection score), test (all reported).
dev/train/val events are in-sample for the acceleration objective; the closed-loop D is not a training target.

## Notes

- M-roll-200 seed 0: composite system, own nets for ['ACC-min'], ['human', 'ACC-max'] borrowed from M-roll
- M-roll-200 seed 1: composite system, own nets for ['ACC-min'], ['human', 'ACC-max'] borrowed from M-roll
- M-roll-200 seed 2: composite system, own nets for ['ACC-min'], ['human', 'ACC-max'] borrowed from M-roll
- M-roll-200 seed 3: composite system, own nets for ['ACC-min'], ['human', 'ACC-max'] borrowed from M-roll
- M-roll-200 seed 4: composite system, own nets for ['ACC-min'], ['human', 'ACC-max'] borrowed from M-roll
- cf baseline comparison BLOCKED: Inputs\cf_baseline_predictions.json not present

## Seed-mean of per-seed scores, split = dev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.776 | 0.768 | 0.784 | 0.0615 | 0.778 | 0.0614 |
| M-roll | 5 | 0.780 | 0.772 | 0.784 | 0.0613 | 0.780 | 0.0613 |
| U-roll | 5 | 0.820 | 0.795 | 0.836 | 0.0540 | 0.831 | 0.0529 |
| U-acc | 5 | 0.827 | 0.795 | 0.844 | 0.0524 | 0.825 | 0.0516 |
| M-roll-200 | 5 | 0.779 | 0.772 | 0.783 | 0.0614 | 0.780 | 0.0613 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.869 | 0.867 | 0.879 | 0.0523 | 0.867 | 0.0523 |
| M-roll | 5 | 0.869 | 0.867 | 0.879 | 0.0524 | 0.867 | 0.0524 |
| U-roll | 5 | 0.760 | 0.673 | 0.867 | 0.0478 | 0.782 | 0.0449 |
| U-acc | 5 | 0.792 | 0.661 | 0.867 | 0.0464 | 0.794 | 0.0459 |
| M-roll-200 | 5 | 0.869 | 0.867 | 0.879 | 0.0524 | 0.867 | 0.0524 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.705 | 0.692 | 0.714 | 0.0645 | 0.708 | 0.0643 |
| M-roll | 5 | 0.710 | 0.699 | 0.716 | 0.0642 | 0.710 | 0.0642 |
| U-roll | 5 | 0.797 | 0.779 | 0.810 | 0.0548 | 0.800 | 0.0543 |
| U-acc | 5 | 0.803 | 0.794 | 0.812 | 0.0528 | 0.808 | 0.0525 |
| M-roll-200 | 5 | 0.708 | 0.699 | 0.713 | 0.0643 | 0.710 | 0.0642 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.948 | 0.937 | 0.951 | 0.0376 | 0.951 | 0.0376 |
| M-roll | 5 | 0.951 | 0.951 | 0.951 | 0.0377 | 0.951 | 0.0377 |
| U-roll | 5 | 0.772 | 0.671 | 0.909 | 0.0513 | 0.741 | 0.0444 |
| U-acc | 5 | 0.827 | 0.650 | 0.923 | 0.0531 | 0.678 | 0.0462 |
| M-roll-200 | 5 | 0.951 | 0.951 | 0.951 | 0.0377 | 0.951 | 0.0377 |

## Seed-mean of per-seed scores, split = test

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.852 | 0.843 | 0.859 | 0.0534 | 0.851 | 0.0534 |
| M-roll | 5 | 0.856 | 0.849 | 0.865 | 0.0533 | 0.856 | 0.0533 |
| U-roll | 5 | 0.877 | 0.863 | 0.892 | 0.0421 | 0.893 | 0.0398 |
| U-acc | 5 | 0.831 | 0.791 | 0.858 | 0.0469 | 0.839 | 0.0446 |
| M-roll-200 | 5 | 0.854 | 0.849 | 0.858 | 0.0533 | 0.854 | 0.0532 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.877 | 0.865 | 0.885 | 0.0294 | 0.865 | 0.0293 |
| M-roll | 5 | 0.869 | 0.856 | 0.879 | 0.0292 | 0.865 | 0.0291 |
| U-roll | 5 | 0.900 | 0.894 | 0.909 | 0.0307 | 0.903 | 0.0292 |
| U-acc | 5 | 0.904 | 0.891 | 0.915 | 0.0431 | 0.938 | 0.0386 |
| M-roll-200 | 5 | 0.869 | 0.856 | 0.879 | 0.0292 | 0.865 | 0.0291 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.727 | 0.711 | 0.742 | 0.0600 | 0.727 | 0.0600 |
| M-roll | 5 | 0.738 | 0.724 | 0.756 | 0.0600 | 0.739 | 0.0600 |
| U-roll | 5 | 0.811 | 0.802 | 0.820 | 0.0418 | 0.810 | 0.0413 |
| U-acc | 5 | 0.789 | 0.772 | 0.805 | 0.0433 | 0.793 | 0.0431 |
| M-roll-200 | 5 | 0.734 | 0.724 | 0.745 | 0.0600 | 0.736 | 0.0600 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.924 | 0.905 | 0.952 | 0.0517 | 0.905 | 0.0517 |
| M-roll | 5 | 0.943 | 0.905 | 0.952 | 0.0511 | 0.952 | 0.0511 |
| U-roll | 5 | 0.810 | 0.619 | 0.929 | 0.0672 | 0.857 | 0.0504 |
| U-acc | 5 | 0.700 | 0.381 | 0.833 | 0.0813 | 0.524 | 0.0683 |
| M-roll-200 | 5 | 0.943 | 0.905 | 0.952 | 0.0511 | 0.952 | 0.0511 |

## Paired bootstrap, pooled (model - comparator)

| model_config | seed | comparator | split | n_pairs | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M-roll | 0 | subhi_monotone seed0 | dev | 150 | -0.004 | -0.011 | 0.002 | +0.0001 | -0.0005 | +0.0006 |
| M-roll | 0 | U-roll seed0 | dev | 150 | -0.022 | -0.081 | 0.024 | +0.0061 | +0.0017 | +0.0103 |
| M-roll | 0 | subhi_monotone seed0 | test | 84 | -0.007 | -0.017 | 0.001 | -0.0003 | -0.0009 | +0.0004 |
| M-roll | 0 | U-roll seed0 | test | 84 | -0.032 | -0.070 | 0.002 | +0.0110 | +0.0070 | +0.0150 |
| M-roll | 1 | subhi_monotone seed1 | dev | 150 | 0.011 | -0.005 | 0.032 | -0.0003 | -0.0013 | +0.0008 |
| M-roll | 1 | U-roll seed1 | dev | 150 | -0.051 | -0.101 | -0.012 | +0.0081 | +0.0020 | +0.0140 |
| M-roll | 1 | subhi_monotone seed1 | test | 84 | 0.012 | -0.004 | 0.034 | +0.0001 | -0.0017 | +0.0019 |
| M-roll | 1 | U-roll seed1 | test | 84 | -0.017 | -0.051 | 0.018 | +0.0123 | +0.0074 | +0.0170 |
| M-roll | 2 | subhi_monotone seed2 | dev | 150 | -0.001 | -0.007 | 0.008 | +0.0001 | -0.0007 | +0.0008 |
| M-roll | 2 | U-roll seed2 | dev | 150 | -0.033 | -0.089 | 0.009 | +0.0061 | +0.0015 | +0.0110 |
| M-roll | 2 | subhi_monotone seed2 | test | 84 | 0.001 | -0.013 | 0.023 | +0.0003 | -0.0009 | +0.0014 |
| M-roll | 2 | U-roll seed2 | test | 84 | -0.007 | -0.050 | 0.036 | +0.0086 | +0.0036 | +0.0131 |
| M-roll | 3 | subhi_monotone seed3 | dev | 150 | 0.012 | 0.003 | 0.023 | -0.0010 | -0.0016 | -0.0005 |
| M-roll | 3 | U-roll seed3 | dev | 150 | -0.057 | -0.118 | -0.010 | +0.0094 | +0.0038 | +0.0153 |
| M-roll | 3 | subhi_monotone seed3 | test | 84 | 0.006 | -0.003 | 0.014 | -0.0010 | -0.0017 | -0.0003 |
| M-roll | 3 | U-roll seed3 | test | 84 | -0.026 | -0.074 | 0.012 | +0.0125 | +0.0078 | +0.0173 |
| M-roll | 4 | subhi_monotone seed4 | dev | 150 | 0.000 | -0.009 | 0.010 | +0.0000 | -0.0008 | +0.0008 |
| M-roll | 4 | U-roll seed4 | dev | 150 | -0.035 | -0.099 | 0.016 | +0.0068 | +0.0002 | +0.0129 |
| M-roll | 4 | subhi_monotone seed4 | test | 84 | 0.006 | -0.006 | 0.015 | +0.0005 | -0.0005 | +0.0015 |
| M-roll | 4 | U-roll seed4 | test | 84 | -0.027 | -0.068 | 0.012 | +0.0115 | +0.0044 | +0.0184 |
| M-roll | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.002 | -0.004 | 0.008 | -0.0001 | -0.0006 | +0.0003 |
| M-roll | ensemble | U-roll ensemble | dev | 150 | -0.051 | -0.104 | -0.010 | +0.0084 | +0.0035 | +0.0134 |
| M-roll | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.005 | -0.006 | 0.023 | -0.0001 | -0.0009 | +0.0008 |
| M-roll | ensemble | U-roll ensemble | test | 84 | -0.037 | -0.070 | -0.007 | +0.0134 | +0.0092 | +0.0176 |
| U-roll | 0 | subhi_monotone seed0 | dev | 150 | 0.018 | -0.028 | 0.075 | -0.0059 | -0.0101 | -0.0017 |
| U-roll | 0 | subhi_monotone seed0 | test | 84 | 0.025 | -0.007 | 0.060 | -0.0113 | -0.0149 | -0.0076 |
| U-roll | 1 | subhi_monotone seed1 | dev | 150 | 0.061 | 0.013 | 0.130 | -0.0084 | -0.0145 | -0.0024 |
| U-roll | 1 | subhi_monotone seed1 | test | 84 | 0.028 | -0.010 | 0.073 | -0.0122 | -0.0167 | -0.0078 |
| U-roll | 2 | subhi_monotone seed2 | dev | 150 | 0.032 | -0.013 | 0.089 | -0.0060 | -0.0107 | -0.0015 |
| U-roll | 2 | subhi_monotone seed2 | test | 84 | 0.007 | -0.040 | 0.064 | -0.0084 | -0.0133 | -0.0033 |
| U-roll | 3 | subhi_monotone seed3 | dev | 150 | 0.069 | 0.018 | 0.137 | -0.0104 | -0.0162 | -0.0049 |
| U-roll | 3 | subhi_monotone seed3 | test | 84 | 0.032 | -0.010 | 0.081 | -0.0135 | -0.0180 | -0.0089 |
| U-roll | 4 | subhi_monotone seed4 | dev | 150 | 0.036 | -0.018 | 0.099 | -0.0068 | -0.0130 | -0.0002 |
| U-roll | 4 | subhi_monotone seed4 | test | 84 | 0.033 | -0.006 | 0.071 | -0.0110 | -0.0178 | -0.0041 |
| U-roll | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.052 | 0.009 | 0.107 | -0.0085 | -0.0135 | -0.0036 |
| U-roll | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.042 | 0.009 | 0.084 | -0.0136 | -0.0177 | -0.0095 |
| U-acc | 0 | subhi_monotone seed0 | dev | 150 | 0.067 | 0.030 | 0.116 | -0.0106 | -0.0145 | -0.0066 |
| U-acc | 0 | U-roll seed0 | dev | 150 | 0.049 | 0.015 | 0.092 | -0.0046 | -0.0069 | -0.0026 |
| U-acc | 0 | subhi_monotone seed0 | test | 84 | -0.016 | -0.057 | 0.014 | -0.0072 | -0.0113 | -0.0033 |
| U-acc | 0 | U-roll seed0 | test | 84 | -0.040 | -0.085 | -0.012 | +0.0041 | +0.0016 | +0.0067 |
| U-acc | 1 | subhi_monotone seed1 | dev | 150 | 0.072 | 0.025 | 0.131 | -0.0115 | -0.0171 | -0.0064 |
| U-acc | 1 | U-roll seed1 | dev | 150 | 0.010 | -0.016 | 0.038 | -0.0032 | -0.0068 | -0.0003 |
| U-acc | 1 | subhi_monotone seed1 | test | 84 | -0.000 | -0.064 | 0.057 | -0.0087 | -0.0135 | -0.0043 |
| U-acc | 1 | U-roll seed1 | test | 84 | -0.029 | -0.076 | 0.009 | +0.0035 | -0.0004 | +0.0068 |
| U-acc | 2 | subhi_monotone seed2 | dev | 150 | 0.049 | 0.013 | 0.096 | -0.0100 | -0.0148 | -0.0054 |
| U-acc | 2 | U-roll seed2 | dev | 150 | 0.016 | -0.006 | 0.038 | -0.0040 | -0.0066 | -0.0019 |
| U-acc | 2 | subhi_monotone seed2 | test | 84 | -0.038 | -0.082 | 0.005 | -0.0075 | -0.0127 | -0.0022 |
| U-acc | 2 | U-roll seed2 | test | 84 | -0.045 | -0.089 | -0.010 | +0.0008 | -0.0043 | +0.0068 |
| U-acc | 3 | subhi_monotone seed3 | dev | 150 | 0.053 | 0.010 | 0.114 | -0.0096 | -0.0141 | -0.0053 |
| U-acc | 3 | U-roll seed3 | dev | 150 | -0.016 | -0.033 | -0.001 | +0.0008 | -0.0013 | +0.0028 |
| U-acc | 3 | subhi_monotone seed3 | test | 84 | 0.015 | -0.028 | 0.066 | -0.0097 | -0.0149 | -0.0044 |
| U-acc | 3 | U-roll seed3 | test | 84 | -0.017 | -0.043 | 0.008 | +0.0038 | +0.0008 | +0.0072 |
| U-acc | 4 | subhi_monotone seed4 | dev | 150 | 0.012 | -0.059 | 0.082 | -0.0037 | -0.0122 | +0.0064 |
| U-acc | 4 | U-roll seed4 | dev | 150 | -0.024 | -0.057 | 0.007 | +0.0031 | -0.0016 | +0.0081 |
| U-acc | 4 | subhi_monotone seed4 | test | 84 | -0.068 | -0.145 | 0.009 | +0.0007 | -0.0115 | +0.0125 |
| U-acc | 4 | U-roll seed4 | test | 84 | -0.101 | -0.159 | -0.049 | +0.0117 | +0.0053 | +0.0183 |
| U-acc | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.047 | 0.004 | 0.102 | -0.0098 | -0.0147 | -0.0051 |
| U-acc | ensemble | U-roll ensemble | dev | 150 | -0.005 | -0.035 | 0.019 | -0.0013 | -0.0037 | +0.0009 |
| U-acc | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.012 | -0.056 | 0.028 | -0.0088 | -0.0141 | -0.0037 |
| U-acc | ensemble | U-roll ensemble | test | 84 | -0.054 | -0.096 | -0.022 | +0.0048 | +0.0006 | +0.0090 |
| M-roll-200 | 0 | subhi_monotone seed0 | dev | 150 | -0.004 | -0.011 | 0.002 | +0.0001 | -0.0005 | +0.0006 |
| M-roll-200 | 0 | U-roll seed0 | dev | 150 | -0.022 | -0.081 | 0.024 | +0.0061 | +0.0017 | +0.0103 |
| M-roll-200 | 0 | subhi_monotone seed0 | test | 84 | -0.007 | -0.017 | 0.001 | -0.0003 | -0.0009 | +0.0004 |
| M-roll-200 | 0 | U-roll seed0 | test | 84 | -0.032 | -0.070 | 0.002 | +0.0110 | +0.0070 | +0.0150 |
| M-roll-200 | 1 | subhi_monotone seed1 | dev | 150 | 0.011 | -0.005 | 0.032 | -0.0003 | -0.0013 | +0.0008 |
| M-roll-200 | 1 | U-roll seed1 | dev | 150 | -0.051 | -0.101 | -0.012 | +0.0081 | +0.0020 | +0.0140 |
| M-roll-200 | 1 | subhi_monotone seed1 | test | 84 | 0.012 | -0.004 | 0.034 | +0.0001 | -0.0017 | +0.0019 |
| M-roll-200 | 1 | U-roll seed1 | test | 84 | -0.017 | -0.051 | 0.018 | +0.0123 | +0.0074 | +0.0170 |
| M-roll-200 | 2 | subhi_monotone seed2 | dev | 150 | -0.001 | -0.007 | 0.008 | +0.0001 | -0.0007 | +0.0008 |
| M-roll-200 | 2 | U-roll seed2 | dev | 150 | -0.033 | -0.089 | 0.009 | +0.0061 | +0.0015 | +0.0110 |
| M-roll-200 | 2 | subhi_monotone seed2 | test | 84 | 0.001 | -0.013 | 0.023 | +0.0003 | -0.0009 | +0.0014 |
| M-roll-200 | 2 | U-roll seed2 | test | 84 | -0.007 | -0.050 | 0.036 | +0.0086 | +0.0036 | +0.0131 |
| M-roll-200 | 3 | subhi_monotone seed3 | dev | 150 | 0.012 | 0.003 | 0.023 | -0.0010 | -0.0016 | -0.0005 |
| M-roll-200 | 3 | U-roll seed3 | dev | 150 | -0.057 | -0.118 | -0.010 | +0.0094 | +0.0038 | +0.0153 |
| M-roll-200 | 3 | subhi_monotone seed3 | test | 84 | 0.006 | -0.003 | 0.014 | -0.0010 | -0.0017 | -0.0003 |
| M-roll-200 | 3 | U-roll seed3 | test | 84 | -0.026 | -0.074 | 0.012 | +0.0125 | +0.0078 | +0.0173 |
| M-roll-200 | 4 | subhi_monotone seed4 | dev | 150 | -0.006 | -0.016 | 0.002 | +0.0002 | -0.0002 | +0.0007 |
| M-roll-200 | 4 | U-roll seed4 | dev | 150 | -0.041 | -0.110 | 0.015 | +0.0070 | +0.0004 | +0.0134 |
| M-roll-200 | 4 | subhi_monotone seed4 | test | 84 | -0.002 | -0.020 | 0.010 | +0.0004 | -0.0002 | +0.0009 |
| M-roll-200 | 4 | U-roll seed4 | test | 84 | -0.034 | -0.079 | 0.009 | +0.0114 | +0.0041 | +0.0184 |
| M-roll-200 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.002 | -0.003 | 0.007 | -0.0001 | -0.0004 | +0.0002 |
| M-roll-200 | ensemble | U-roll ensemble | dev | 150 | -0.050 | -0.105 | -0.009 | +0.0084 | +0.0035 | +0.0133 |
| M-roll-200 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.003 | -0.006 | 0.014 | -0.0001 | -0.0008 | +0.0005 |
| M-roll-200 | ensemble | U-roll ensemble | test | 84 | -0.039 | -0.077 | -0.008 | +0.0134 | +0.0091 | +0.0177 |

Per-controller paired results: `paired_summary.csv`, `paired_bootstrap.json`. Per-pair predictions: `predictions/`.
