# Stage 2 summary

Config: `Configs/stage2/candidates.toml`. Stateful canonical numpy replay (events_v4), Stage-0 score function, n_boot=1000 (CIs) / 1000 (paired). Splits: train, val, dev = train+val (model-selection score), test (all reported).
dev/train/val events are in-sample for the acceleration objective; the closed-loop D is not a training target.
Pre-history = recorded past samples before window_start; cold-start counts: `cold_start_counts.json`.

## Notes

- cf baseline comparison BLOCKED: Inputs/cf_baseline_predictions.json not present

## Seed-mean of per-seed scores, split = dev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.776 | 0.768 | 0.784 | 0.0615 | 0.778 | 0.0614 |
| U-lag | 5 | 0.805 | 0.787 | 0.822 | 0.0573 | 0.819 | 0.0564 |
| U-lag-teacher | 5 | 0.790 | 0.778 | 0.804 | 0.0605 | 0.795 | 0.0602 |
| M-lag | 5 | 0.765 | 0.758 | 0.771 | 0.0638 | 0.766 | 0.0638 |
| U-hist10 | 5 | 0.805 | 0.754 | 0.834 | 0.0554 | 0.813 | 0.0543 |
| U-hist30 | 5 | 0.830 | 0.803 | 0.838 | 0.0507 | 0.834 | 0.0497 |
| U-roll-w2 | 5 | 0.810 | 0.767 | 0.833 | 0.0556 | 0.825 | 0.0546 |
| U-roll-h150 | 5 | 0.823 | 0.812 | 0.832 | 0.0552 | 0.828 | 0.0543 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.869 | 0.867 | 0.879 | 0.0523 | 0.867 | 0.0523 |
| U-lag | 5 | 0.702 | 0.624 | 0.770 | 0.0542 | 0.758 | 0.0520 |
| U-lag-teacher | 5 | 0.789 | 0.758 | 0.867 | 0.0491 | 0.806 | 0.0490 |
| M-lag | 5 | 0.896 | 0.867 | 0.964 | 0.0467 | 0.891 | 0.0467 |
| U-hist10 | 5 | 0.675 | 0.491 | 0.842 | 0.0564 | 0.697 | 0.0528 |
| U-hist30 | 5 | 0.709 | 0.564 | 0.794 | 0.0571 | 0.673 | 0.0545 |
| U-roll-w2 | 5 | 0.704 | 0.612 | 0.782 | 0.0502 | 0.745 | 0.0483 |
| U-roll-h150 | 5 | 0.753 | 0.721 | 0.794 | 0.0503 | 0.745 | 0.0486 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.705 | 0.692 | 0.714 | 0.0645 | 0.708 | 0.0643 |
| U-lag | 5 | 0.789 | 0.781 | 0.809 | 0.0581 | 0.791 | 0.0579 |
| U-lag-teacher | 5 | 0.732 | 0.715 | 0.751 | 0.0636 | 0.736 | 0.0634 |
| M-lag | 5 | 0.708 | 0.705 | 0.712 | 0.0661 | 0.708 | 0.0661 |
| U-hist10 | 5 | 0.755 | 0.685 | 0.789 | 0.0572 | 0.761 | 0.0565 |
| U-hist30 | 5 | 0.787 | 0.757 | 0.798 | 0.0529 | 0.789 | 0.0524 |
| U-roll-w2 | 5 | 0.791 | 0.774 | 0.804 | 0.0564 | 0.794 | 0.0558 |
| U-roll-h150 | 5 | 0.790 | 0.781 | 0.798 | 0.0564 | 0.793 | 0.0561 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.948 | 0.937 | 0.951 | 0.0376 | 0.951 | 0.0376 |
| U-lag | 5 | 0.743 | 0.678 | 0.860 | 0.0522 | 0.706 | 0.0443 |
| U-lag-teacher | 5 | 0.880 | 0.734 | 0.944 | 0.0374 | 0.923 | 0.0358 |
| M-lag | 5 | 0.895 | 0.867 | 0.923 | 0.0540 | 0.895 | 0.0540 |
| U-hist10 | 5 | 0.906 | 0.783 | 0.986 | 0.0345 | 0.916 | 0.0327 |
| U-hist30 | 5 | 0.959 | 0.916 | 0.979 | 0.0228 | 0.986 | 0.0172 |
| U-roll-w2 | 5 | 0.641 | 0.434 | 0.825 | 0.0522 | 0.699 | 0.0467 |
| U-roll-h150 | 5 | 0.898 | 0.811 | 0.993 | 0.0464 | 0.937 | 0.0402 |

## Seed-mean of per-seed scores, split = test

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.852 | 0.843 | 0.859 | 0.0534 | 0.851 | 0.0534 |
| U-lag | 5 | 0.826 | 0.801 | 0.844 | 0.0481 | 0.841 | 0.0469 |
| U-lag-teacher | 5 | 0.719 | 0.670 | 0.781 | 0.0557 | 0.723 | 0.0547 |
| M-lag | 5 | 0.814 | 0.810 | 0.818 | 0.0492 | 0.812 | 0.0491 |
| U-hist10 | 5 | 0.838 | 0.815 | 0.851 | 0.0483 | 0.846 | 0.0472 |
| U-hist30 | 5 | 0.866 | 0.836 | 0.882 | 0.0420 | 0.873 | 0.0403 |
| U-roll-w2 | 5 | 0.873 | 0.841 | 0.898 | 0.0442 | 0.890 | 0.0432 |
| U-roll-h150 | 5 | 0.876 | 0.865 | 0.884 | 0.0452 | 0.881 | 0.0443 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.877 | 0.865 | 0.885 | 0.0294 | 0.865 | 0.0293 |
| U-lag | 5 | 0.915 | 0.891 | 0.935 | 0.0282 | 0.921 | 0.0269 |
| U-lag-teacher | 5 | 0.839 | 0.768 | 0.882 | 0.0277 | 0.856 | 0.0251 |
| M-lag | 5 | 0.844 | 0.829 | 0.850 | 0.0339 | 0.850 | 0.0337 |
| U-hist10 | 5 | 0.902 | 0.868 | 0.932 | 0.0305 | 0.900 | 0.0280 |
| U-hist30 | 5 | 0.889 | 0.862 | 0.906 | 0.0274 | 0.918 | 0.0241 |
| U-roll-w2 | 5 | 0.895 | 0.874 | 0.906 | 0.0303 | 0.903 | 0.0295 |
| U-roll-h150 | 5 | 0.895 | 0.882 | 0.912 | 0.0305 | 0.906 | 0.0294 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.727 | 0.711 | 0.742 | 0.0600 | 0.727 | 0.0600 |
| U-lag | 5 | 0.734 | 0.722 | 0.745 | 0.0495 | 0.731 | 0.0494 |
| U-lag-teacher | 5 | 0.433 | 0.329 | 0.554 | 0.0642 | 0.435 | 0.0639 |
| M-lag | 5 | 0.658 | 0.650 | 0.669 | 0.0529 | 0.651 | 0.0529 |
| U-hist10 | 5 | 0.679 | 0.642 | 0.702 | 0.0545 | 0.683 | 0.0540 |
| U-hist30 | 5 | 0.731 | 0.677 | 0.767 | 0.0482 | 0.738 | 0.0475 |
| U-roll-w2 | 5 | 0.814 | 0.804 | 0.831 | 0.0453 | 0.815 | 0.0446 |
| U-roll-h150 | 5 | 0.814 | 0.786 | 0.829 | 0.0470 | 0.819 | 0.0466 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.924 | 0.905 | 0.952 | 0.0517 | 0.905 | 0.0517 |
| U-lag | 5 | 0.543 | 0.405 | 0.690 | 0.0773 | 0.667 | 0.0686 |
| U-lag-teacher | 5 | 0.876 | 0.810 | 0.952 | 0.0482 | 0.881 | 0.0450 |
| M-lag | 5 | 0.929 | 0.929 | 0.929 | 0.0518 | 0.929 | 0.0514 |
| U-hist10 | 5 | 0.900 | 0.881 | 0.905 | 0.0374 | 0.905 | 0.0342 |
| U-hist30 | 5 | 0.905 | 0.762 | 0.952 | 0.0248 | 0.929 | 0.0190 |
| U-roll-w2 | 5 | 0.633 | 0.333 | 0.833 | 0.0643 | 0.857 | 0.0608 |
| U-roll-h150 | 5 | 0.857 | 0.786 | 0.929 | 0.0614 | 0.929 | 0.0567 |

## Paired bootstrap, pooled (model - comparator)

| model_config | seed | comparator | split | n_pairs | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-lag | 0 | subhi_monotone seed0 | dev | 150 | 0.025 | -0.022 | 0.076 | -0.0040 | -0.0113 | +0.0031 |
| U-lag | 0 | stage1:U-roll seed0 | dev | 150 | 0.007 | -0.013 | 0.023 | +0.0019 | -0.0026 | +0.0067 |
| U-lag | 0 | stage1:M-roll seed0 | dev | 150 | 0.029 | -0.018 | 0.083 | -0.0042 | -0.0115 | +0.0032 |
| U-lag | 0 | subhi_monotone seed0 | test | 84 | -0.019 | -0.052 | 0.013 | -0.0063 | -0.0134 | +0.0015 |
| U-lag | 0 | stage1:U-roll seed0 | test | 84 | -0.044 | -0.084 | -0.007 | +0.0050 | -0.0012 | +0.0119 |
| U-lag | 0 | stage1:M-roll seed0 | test | 84 | -0.012 | -0.043 | 0.021 | -0.0060 | -0.0131 | +0.0015 |
| U-lag | 1 | subhi_monotone seed1 | dev | 150 | 0.035 | -0.023 | 0.101 | -0.0039 | -0.0117 | +0.0042 |
| U-lag | 1 | stage1:U-roll seed1 | dev | 150 | -0.026 | -0.052 | -0.005 | +0.0045 | +0.0008 | +0.0085 |
| U-lag | 1 | stage1:M-roll seed1 | dev | 150 | 0.024 | -0.023 | 0.077 | -0.0036 | -0.0113 | +0.0044 |
| U-lag | 1 | subhi_monotone seed1 | test | 84 | -0.018 | -0.054 | 0.025 | -0.0058 | -0.0127 | +0.0015 |
| U-lag | 1 | stage1:U-roll seed1 | test | 84 | -0.047 | -0.069 | -0.022 | +0.0063 | +0.0005 | +0.0125 |
| U-lag | 1 | stage1:M-roll seed1 | test | 84 | -0.030 | -0.067 | 0.012 | -0.0060 | -0.0134 | +0.0023 |
| U-lag | 2 | subhi_monotone seed2 | dev | 150 | 0.006 | -0.068 | 0.077 | -0.0022 | -0.0107 | +0.0062 |
| U-lag | 2 | stage1:U-roll seed2 | dev | 150 | -0.027 | -0.083 | 0.021 | +0.0038 | -0.0017 | +0.0099 |
| U-lag | 2 | stage1:M-roll seed2 | dev | 150 | 0.006 | -0.068 | 0.076 | -0.0023 | -0.0110 | +0.0062 |
| U-lag | 2 | subhi_monotone seed2 | test | 84 | -0.055 | -0.123 | 0.017 | -0.0027 | -0.0110 | +0.0065 |
| U-lag | 2 | stage1:U-roll seed2 | test | 84 | -0.062 | -0.109 | -0.009 | +0.0057 | -0.0020 | +0.0142 |
| U-lag | 2 | stage1:M-roll seed2 | test | 84 | -0.056 | -0.122 | 0.013 | -0.0030 | -0.0116 | +0.0067 |
| U-lag | 3 | subhi_monotone seed3 | dev | 150 | 0.054 | -0.006 | 0.127 | -0.0067 | -0.0154 | +0.0017 |
| U-lag | 3 | stage1:U-roll seed3 | dev | 150 | -0.014 | -0.039 | 0.005 | +0.0037 | -0.0009 | +0.0085 |
| U-lag | 3 | stage1:M-roll seed3 | dev | 150 | 0.043 | -0.012 | 0.111 | -0.0057 | -0.0143 | +0.0028 |
| U-lag | 3 | subhi_monotone seed3 | test | 84 | 0.001 | -0.038 | 0.048 | -0.0068 | -0.0136 | +0.0002 |
| U-lag | 3 | stage1:U-roll seed3 | test | 84 | -0.031 | -0.050 | -0.012 | +0.0067 | +0.0007 | +0.0126 |
| U-lag | 3 | stage1:M-roll seed3 | test | 84 | -0.005 | -0.043 | 0.041 | -0.0058 | -0.0128 | +0.0013 |
| U-lag | 4 | subhi_monotone seed4 | dev | 150 | 0.022 | -0.027 | 0.078 | -0.0041 | -0.0118 | +0.0035 |
| U-lag | 4 | stage1:U-roll seed4 | dev | 150 | -0.014 | -0.044 | 0.010 | +0.0027 | -0.0024 | +0.0076 |
| U-lag | 4 | stage1:M-roll seed4 | dev | 150 | 0.022 | -0.027 | 0.077 | -0.0041 | -0.0119 | +0.0034 |
| U-lag | 4 | subhi_monotone seed4 | test | 84 | -0.038 | -0.080 | 0.006 | -0.0047 | -0.0115 | +0.0027 |
| U-lag | 4 | stage1:U-roll seed4 | test | 84 | -0.071 | -0.100 | -0.044 | +0.0063 | -0.0002 | +0.0131 |
| U-lag | 4 | stage1:M-roll seed4 | test | 84 | -0.044 | -0.086 | 0.005 | -0.0052 | -0.0128 | +0.0031 |
| U-lag | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.040 | -0.008 | 0.094 | -0.0050 | -0.0126 | +0.0027 |
| U-lag | ensemble | stage1:U-roll ensemble | dev | 150 | -0.012 | -0.037 | 0.005 | +0.0036 | -0.0007 | +0.0080 |
| U-lag | ensemble | stage1:M-roll ensemble | dev | 150 | 0.038 | -0.009 | 0.091 | -0.0048 | -0.0125 | +0.0028 |
| U-lag | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.010 | -0.037 | 0.023 | -0.0064 | -0.0131 | +0.0006 |
| U-lag | ensemble | stage1:U-roll ensemble | test | 84 | -0.052 | -0.084 | -0.025 | +0.0071 | +0.0012 | +0.0138 |
| U-lag | ensemble | stage1:M-roll ensemble | test | 84 | -0.015 | -0.045 | 0.017 | -0.0063 | -0.0134 | +0.0013 |
| U-lag-teacher | 0 | subhi_monotone seed0 | dev | 150 | 0.009 | -0.035 | 0.048 | +0.0006 | -0.0040 | +0.0047 |
| U-lag-teacher | 0 | stage1:U-roll seed0 | dev | 150 | -0.009 | -0.081 | 0.042 | +0.0065 | +0.0024 | +0.0103 |
| U-lag-teacher | 0 | stage1:M-roll seed0 | dev | 150 | 0.014 | -0.030 | 0.052 | +0.0004 | -0.0045 | +0.0047 |
| U-lag-teacher | 0 | subhi_monotone seed0 | test | 84 | -0.169 | -0.234 | -0.117 | +0.0054 | -0.0006 | +0.0117 |
| U-lag-teacher | 0 | stage1:U-roll seed0 | test | 84 | -0.194 | -0.255 | -0.143 | +0.0167 | +0.0116 | +0.0222 |
| U-lag-teacher | 0 | stage1:M-roll seed0 | test | 84 | -0.161 | -0.228 | -0.109 | +0.0057 | -0.0004 | +0.0118 |
| U-lag-teacher | 1 | subhi_monotone seed1 | dev | 150 | 0.007 | -0.032 | 0.043 | +0.0007 | -0.0038 | +0.0047 |
| U-lag-teacher | 1 | stage1:U-roll seed1 | dev | 150 | -0.054 | -0.136 | -0.002 | +0.0090 | +0.0042 | +0.0142 |
| U-lag-teacher | 1 | stage1:M-roll seed1 | dev | 150 | -0.004 | -0.052 | 0.034 | +0.0009 | -0.0038 | +0.0050 |
| U-lag-teacher | 1 | subhi_monotone seed1 | test | 84 | -0.150 | -0.215 | -0.086 | +0.0047 | -0.0018 | +0.0110 |
| U-lag-teacher | 1 | stage1:U-roll seed1 | test | 84 | -0.178 | -0.242 | -0.123 | +0.0169 | +0.0113 | +0.0225 |
| U-lag-teacher | 1 | stage1:M-roll seed1 | test | 84 | -0.162 | -0.227 | -0.106 | +0.0046 | -0.0023 | +0.0112 |
| U-lag-teacher | 2 | subhi_monotone seed2 | dev | 150 | 0.022 | -0.018 | 0.060 | -0.0037 | -0.0094 | +0.0020 |
| U-lag-teacher | 2 | stage1:U-roll seed2 | dev | 150 | -0.011 | -0.064 | 0.029 | +0.0023 | -0.0022 | +0.0064 |
| U-lag-teacher | 2 | stage1:M-roll seed2 | dev | 150 | 0.022 | -0.016 | 0.060 | -0.0038 | -0.0097 | +0.0023 |
| U-lag-teacher | 2 | subhi_monotone seed2 | test | 84 | -0.074 | -0.124 | -0.031 | -0.0031 | -0.0096 | +0.0040 |
| U-lag-teacher | 2 | stage1:U-roll seed2 | test | 84 | -0.082 | -0.144 | -0.028 | +0.0053 | -0.0000 | +0.0114 |
| U-lag-teacher | 2 | stage1:M-roll seed2 | test | 84 | -0.075 | -0.129 | -0.034 | -0.0033 | -0.0100 | +0.0039 |
| U-lag-teacher | 3 | subhi_monotone seed3 | dev | 150 | 0.036 | -0.006 | 0.081 | -0.0033 | -0.0091 | +0.0023 |
| U-lag-teacher | 3 | stage1:U-roll seed3 | dev | 150 | -0.032 | -0.087 | 0.003 | +0.0071 | +0.0031 | +0.0108 |
| U-lag-teacher | 3 | stage1:M-roll seed3 | dev | 150 | 0.025 | -0.015 | 0.066 | -0.0023 | -0.0082 | +0.0034 |
| U-lag-teacher | 3 | subhi_monotone seed3 | test | 84 | -0.085 | -0.142 | -0.035 | -0.0014 | -0.0085 | +0.0065 |
| U-lag-teacher | 3 | stage1:U-roll seed3 | test | 84 | -0.117 | -0.171 | -0.074 | +0.0121 | +0.0073 | +0.0175 |
| U-lag-teacher | 3 | stage1:M-roll seed3 | test | 84 | -0.091 | -0.146 | -0.042 | -0.0004 | -0.0078 | +0.0074 |
| U-lag-teacher | 4 | subhi_monotone seed4 | dev | 150 | -0.006 | -0.053 | 0.032 | +0.0008 | -0.0036 | +0.0048 |
| U-lag-teacher | 4 | stage1:U-roll seed4 | dev | 150 | -0.041 | -0.134 | 0.022 | +0.0076 | +0.0017 | +0.0134 |
| U-lag-teacher | 4 | stage1:M-roll seed4 | dev | 150 | -0.006 | -0.057 | 0.036 | +0.0008 | -0.0036 | +0.0047 |
| U-lag-teacher | 4 | subhi_monotone seed4 | test | 84 | -0.190 | -0.266 | -0.130 | +0.0060 | +0.0008 | +0.0115 |
| U-lag-teacher | 4 | stage1:U-roll seed4 | test | 84 | -0.222 | -0.293 | -0.158 | +0.0170 | +0.0104 | +0.0235 |
| U-lag-teacher | 4 | stage1:M-roll seed4 | test | 84 | -0.195 | -0.266 | -0.138 | +0.0055 | -0.0004 | +0.0117 |
| U-lag-teacher | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.017 | -0.022 | 0.053 | -0.0012 | -0.0059 | +0.0035 |
| U-lag-teacher | ensemble | stage1:U-roll ensemble | dev | 150 | -0.035 | -0.105 | 0.009 | +0.0073 | +0.0032 | +0.0110 |
| U-lag-teacher | ensemble | stage1:M-roll ensemble | dev | 150 | 0.015 | -0.027 | 0.051 | -0.0011 | -0.0058 | +0.0035 |
| U-lag-teacher | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.129 | -0.195 | -0.074 | +0.0014 | -0.0045 | +0.0077 |
| U-lag-teacher | ensemble | stage1:U-roll ensemble | test | 84 | -0.171 | -0.229 | -0.122 | +0.0149 | +0.0099 | +0.0201 |
| U-lag-teacher | ensemble | stage1:M-roll ensemble | test | 84 | -0.134 | -0.199 | -0.085 | +0.0015 | -0.0047 | +0.0080 |
| M-lag | 0 | subhi_monotone seed0 | dev | 150 | -0.006 | -0.038 | 0.017 | +0.0025 | -0.0020 | +0.0077 |
| M-lag | 0 | stage1:U-roll seed0 | dev | 150 | -0.024 | -0.089 | 0.020 | +0.0085 | +0.0052 | +0.0117 |
| M-lag | 0 | stage1:M-roll seed0 | dev | 150 | -0.002 | -0.033 | 0.023 | +0.0024 | -0.0022 | +0.0075 |
| M-lag | 0 | subhi_monotone seed0 | test | 84 | -0.047 | -0.075 | -0.016 | -0.0037 | -0.0102 | +0.0036 |
| M-lag | 0 | stage1:U-roll seed0 | test | 84 | -0.072 | -0.118 | -0.024 | +0.0076 | +0.0013 | +0.0142 |
| M-lag | 0 | stage1:M-roll seed0 | test | 84 | -0.040 | -0.065 | -0.010 | -0.0034 | -0.0097 | +0.0036 |
| M-lag | 1 | subhi_monotone seed1 | dev | 150 | -0.007 | -0.041 | 0.019 | +0.0025 | -0.0023 | +0.0077 |
| M-lag | 1 | stage1:U-roll seed1 | dev | 150 | -0.068 | -0.141 | -0.018 | +0.0109 | +0.0068 | +0.0149 |
| M-lag | 1 | stage1:M-roll seed1 | dev | 150 | -0.017 | -0.053 | 0.012 | +0.0028 | -0.0022 | +0.0082 |
| M-lag | 1 | subhi_monotone seed1 | test | 84 | -0.029 | -0.059 | 0.004 | -0.0042 | -0.0107 | +0.0030 |
| M-lag | 1 | stage1:U-roll seed1 | test | 84 | -0.058 | -0.108 | -0.008 | +0.0080 | +0.0024 | +0.0137 |
| M-lag | 1 | stage1:M-roll seed1 | test | 84 | -0.041 | -0.074 | -0.004 | -0.0043 | -0.0114 | +0.0036 |
| M-lag | 2 | subhi_monotone seed2 | dev | 150 | -0.012 | -0.044 | 0.012 | +0.0016 | -0.0030 | +0.0066 |
| M-lag | 2 | stage1:U-roll seed2 | dev | 150 | -0.044 | -0.115 | 0.007 | +0.0076 | +0.0036 | +0.0119 |
| M-lag | 2 | stage1:M-roll seed2 | dev | 150 | -0.011 | -0.044 | 0.016 | +0.0015 | -0.0035 | +0.0065 |
| M-lag | 2 | subhi_monotone seed2 | test | 84 | -0.037 | -0.062 | -0.008 | -0.0051 | -0.0120 | +0.0027 |
| M-lag | 2 | stage1:U-roll seed2 | test | 84 | -0.045 | -0.104 | 0.008 | +0.0032 | -0.0043 | +0.0114 |
| M-lag | 2 | stage1:M-roll seed2 | test | 84 | -0.038 | -0.072 | -0.001 | -0.0054 | -0.0128 | +0.0031 |
| M-lag | 3 | subhi_monotone seed3 | dev | 150 | -0.010 | -0.042 | 0.018 | +0.0017 | -0.0033 | +0.0069 |
| M-lag | 3 | stage1:U-roll seed3 | dev | 150 | -0.079 | -0.150 | -0.028 | +0.0122 | +0.0080 | +0.0161 |
| M-lag | 3 | stage1:M-roll seed3 | dev | 150 | -0.022 | -0.057 | 0.007 | +0.0028 | -0.0023 | +0.0082 |
| M-lag | 3 | subhi_monotone seed3 | test | 84 | -0.033 | -0.061 | -0.002 | -0.0043 | -0.0105 | +0.0028 |
| M-lag | 3 | stage1:U-roll seed3 | test | 84 | -0.065 | -0.120 | -0.019 | +0.0092 | +0.0030 | +0.0158 |
| M-lag | 3 | stage1:M-roll seed3 | test | 84 | -0.039 | -0.072 | -0.005 | -0.0032 | -0.0098 | +0.0040 |
| M-lag | 4 | subhi_monotone seed4 | dev | 150 | -0.019 | -0.059 | 0.010 | +0.0032 | -0.0019 | +0.0090 |
| M-lag | 4 | stage1:U-roll seed4 | dev | 150 | -0.055 | -0.128 | -0.006 | +0.0100 | +0.0056 | +0.0146 |
| M-lag | 4 | stage1:M-roll seed4 | dev | 150 | -0.020 | -0.061 | 0.011 | +0.0032 | -0.0020 | +0.0090 |
| M-lag | 4 | subhi_monotone seed4 | test | 84 | -0.044 | -0.081 | -0.011 | -0.0037 | -0.0101 | +0.0037 |
| M-lag | 4 | stage1:U-roll seed4 | test | 84 | -0.077 | -0.127 | -0.025 | +0.0073 | +0.0011 | +0.0137 |
| M-lag | 4 | stage1:M-roll seed4 | test | 84 | -0.050 | -0.084 | -0.014 | -0.0042 | -0.0112 | +0.0041 |
| M-lag | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | -0.012 | -0.046 | 0.013 | +0.0024 | -0.0024 | +0.0077 |
| M-lag | ensemble | stage1:U-roll ensemble | dev | 150 | -0.065 | -0.135 | -0.019 | +0.0110 | +0.0073 | +0.0146 |
| M-lag | ensemble | stage1:M-roll ensemble | dev | 150 | -0.014 | -0.049 | 0.013 | +0.0026 | -0.0023 | +0.0080 |
| M-lag | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.040 | -0.067 | -0.010 | -0.0043 | -0.0107 | +0.0030 |
| M-lag | ensemble | stage1:U-roll ensemble | test | 84 | -0.082 | -0.130 | -0.034 | +0.0092 | +0.0027 | +0.0162 |
| M-lag | ensemble | stage1:M-roll ensemble | test | 84 | -0.045 | -0.077 | -0.009 | -0.0042 | -0.0110 | +0.0036 |
| U-hist10 | 0 | subhi_monotone seed0 | dev | 150 | 0.038 | 0.011 | 0.069 | -0.0068 | -0.0100 | -0.0039 |
| U-hist10 | 0 | stage1:U-roll seed0 | dev | 150 | 0.020 | -0.033 | 0.064 | -0.0009 | -0.0045 | +0.0023 |
| U-hist10 | 0 | stage1:M-roll seed0 | dev | 150 | 0.042 | 0.015 | 0.075 | -0.0070 | -0.0102 | -0.0038 |
| U-hist10 | 0 | subhi_monotone seed0 | test | 84 | -0.033 | -0.070 | 0.009 | -0.0026 | -0.0072 | +0.0018 |
| U-hist10 | 0 | stage1:U-roll seed0 | test | 84 | -0.058 | -0.113 | -0.013 | +0.0087 | +0.0043 | +0.0131 |
| U-hist10 | 0 | stage1:M-roll seed0 | test | 84 | -0.026 | -0.066 | 0.018 | -0.0022 | -0.0070 | +0.0019 |
| U-hist10 | 1 | subhi_monotone seed1 | dev | 150 | -0.018 | -0.057 | 0.012 | -0.0006 | -0.0036 | +0.0024 |
| U-hist10 | 1 | stage1:U-roll seed1 | dev | 150 | -0.079 | -0.161 | -0.020 | +0.0078 | +0.0023 | +0.0135 |
| U-hist10 | 1 | stage1:M-roll seed1 | dev | 150 | -0.029 | -0.075 | 0.008 | -0.0003 | -0.0036 | +0.0030 |
| U-hist10 | 1 | subhi_monotone seed1 | test | 84 | -0.030 | -0.071 | 0.013 | -0.0007 | -0.0053 | +0.0038 |
| U-hist10 | 1 | stage1:U-roll seed1 | test | 84 | -0.058 | -0.109 | -0.019 | +0.0115 | +0.0072 | +0.0159 |
| U-hist10 | 1 | stage1:M-roll seed1 | test | 84 | -0.042 | -0.080 | -0.007 | -0.0008 | -0.0055 | +0.0038 |
| U-hist10 | 2 | subhi_monotone seed2 | dev | 150 | 0.032 | 0.004 | 0.064 | -0.0062 | -0.0100 | -0.0026 |
| U-hist10 | 2 | stage1:U-roll seed2 | dev | 150 | -0.001 | -0.049 | 0.037 | -0.0003 | -0.0042 | +0.0035 |
| U-hist10 | 2 | stage1:M-roll seed2 | dev | 150 | 0.033 | 0.006 | 0.064 | -0.0064 | -0.0103 | -0.0026 |
| U-hist10 | 2 | subhi_monotone seed2 | test | 84 | -0.005 | -0.036 | 0.035 | -0.0075 | -0.0138 | -0.0010 |
| U-hist10 | 2 | stage1:U-roll seed2 | test | 84 | -0.012 | -0.059 | 0.028 | +0.0009 | -0.0048 | +0.0067 |
| U-hist10 | 2 | stage1:M-roll seed2 | test | 84 | -0.005 | -0.036 | 0.025 | -0.0078 | -0.0143 | -0.0011 |
| U-hist10 | 3 | subhi_monotone seed3 | dev | 150 | 0.041 | 0.013 | 0.075 | -0.0079 | -0.0115 | -0.0048 |
| U-hist10 | 3 | stage1:U-roll seed3 | dev | 150 | -0.028 | -0.083 | 0.008 | +0.0025 | -0.0010 | +0.0063 |
| U-hist10 | 3 | stage1:M-roll seed3 | dev | 150 | 0.029 | 0.003 | 0.061 | -0.0068 | -0.0104 | -0.0035 |
| U-hist10 | 3 | subhi_monotone seed3 | test | 84 | 0.005 | -0.028 | 0.047 | -0.0062 | -0.0113 | -0.0013 |
| U-hist10 | 3 | stage1:U-roll seed3 | test | 84 | -0.027 | -0.074 | 0.009 | +0.0073 | +0.0037 | +0.0110 |
| U-hist10 | 3 | stage1:M-roll seed3 | test | 84 | -0.001 | -0.030 | 0.038 | -0.0051 | -0.0105 | -0.0001 |
| U-hist10 | 4 | subhi_monotone seed4 | dev | 150 | 0.050 | 0.022 | 0.081 | -0.0092 | -0.0140 | -0.0048 |
| U-hist10 | 4 | stage1:U-roll seed4 | dev | 150 | 0.014 | -0.043 | 0.067 | -0.0024 | -0.0076 | +0.0021 |
| U-hist10 | 4 | stage1:M-roll seed4 | dev | 150 | 0.050 | 0.022 | 0.082 | -0.0092 | -0.0142 | -0.0048 |
| U-hist10 | 4 | subhi_monotone seed4 | test | 84 | -0.010 | -0.042 | 0.024 | -0.0084 | -0.0141 | -0.0031 |
| U-hist10 | 4 | stage1:U-roll seed4 | test | 84 | -0.043 | -0.095 | 0.006 | +0.0026 | -0.0026 | +0.0079 |
| U-hist10 | 4 | stage1:M-roll seed4 | test | 84 | -0.016 | -0.045 | 0.016 | -0.0089 | -0.0151 | -0.0029 |
| U-hist10 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.034 | 0.009 | 0.063 | -0.0071 | -0.0103 | -0.0040 |
| U-hist10 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.018 | -0.073 | 0.017 | +0.0015 | -0.0020 | +0.0049 |
| U-hist10 | ensemble | stage1:M-roll ensemble | dev | 150 | 0.032 | 0.007 | 0.061 | -0.0069 | -0.0104 | -0.0037 |
| U-hist10 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.005 | -0.036 | 0.039 | -0.0062 | -0.0112 | -0.0014 |
| U-hist10 | ensemble | stage1:U-roll ensemble | test | 84 | -0.047 | -0.094 | -0.008 | +0.0074 | +0.0026 | +0.0120 |
| U-hist10 | ensemble | stage1:M-roll ensemble | test | 84 | -0.010 | -0.040 | 0.024 | -0.0061 | -0.0115 | -0.0011 |
| U-hist30 | 0 | subhi_monotone seed0 | dev | 150 | 0.058 | 0.026 | 0.097 | -0.0118 | -0.0166 | -0.0075 |
| U-hist30 | 0 | stage1:U-roll seed0 | dev | 150 | 0.040 | -0.012 | 0.087 | -0.0059 | -0.0098 | -0.0023 |
| U-hist30 | 0 | stage1:M-roll seed0 | dev | 150 | 0.063 | 0.030 | 0.102 | -0.0120 | -0.0170 | -0.0077 |
| U-hist30 | 0 | subhi_monotone seed0 | test | 84 | 0.002 | -0.035 | 0.047 | -0.0117 | -0.0169 | -0.0063 |
| U-hist30 | 0 | stage1:U-roll seed0 | test | 84 | -0.023 | -0.078 | 0.022 | -0.0004 | -0.0053 | +0.0049 |
| U-hist30 | 0 | stage1:M-roll seed0 | test | 84 | 0.010 | -0.025 | 0.054 | -0.0114 | -0.0165 | -0.0061 |
| U-hist30 | 1 | subhi_monotone seed1 | dev | 150 | 0.063 | 0.030 | 0.103 | -0.0102 | -0.0154 | -0.0056 |
| U-hist30 | 1 | stage1:U-roll seed1 | dev | 150 | 0.001 | -0.055 | 0.050 | -0.0019 | -0.0082 | +0.0032 |
| U-hist30 | 1 | stage1:M-roll seed1 | dev | 150 | 0.052 | 0.021 | 0.091 | -0.0100 | -0.0153 | -0.0053 |
| U-hist30 | 1 | subhi_monotone seed1 | test | 84 | 0.028 | -0.013 | 0.083 | -0.0126 | -0.0179 | -0.0072 |
| U-hist30 | 1 | stage1:U-roll seed1 | test | 84 | -0.000 | -0.037 | 0.039 | -0.0004 | -0.0049 | +0.0035 |
| U-hist30 | 1 | stage1:M-roll seed1 | test | 84 | 0.016 | -0.017 | 0.056 | -0.0127 | -0.0183 | -0.0072 |
| U-hist30 | 2 | subhi_monotone seed2 | dev | 150 | 0.055 | 0.024 | 0.093 | -0.0114 | -0.0165 | -0.0068 |
| U-hist30 | 2 | stage1:U-roll seed2 | dev | 150 | 0.022 | -0.032 | 0.067 | -0.0055 | -0.0101 | -0.0012 |
| U-hist30 | 2 | stage1:M-roll seed2 | dev | 150 | 0.056 | 0.026 | 0.090 | -0.0116 | -0.0169 | -0.0068 |
| U-hist30 | 2 | subhi_monotone seed2 | test | 84 | 0.020 | -0.019 | 0.066 | -0.0123 | -0.0176 | -0.0068 |
| U-hist30 | 2 | stage1:U-roll seed2 | test | 84 | 0.012 | -0.034 | 0.052 | -0.0039 | -0.0094 | +0.0018 |
| U-hist30 | 2 | stage1:M-roll seed2 | test | 84 | 0.019 | -0.016 | 0.053 | -0.0125 | -0.0181 | -0.0068 |
| U-hist30 | 3 | subhi_monotone seed3 | dev | 150 | 0.035 | 0.004 | 0.068 | -0.0089 | -0.0125 | -0.0057 |
| U-hist30 | 3 | stage1:U-roll seed3 | dev | 150 | -0.033 | -0.101 | 0.016 | +0.0015 | -0.0034 | +0.0066 |
| U-hist30 | 3 | stage1:M-roll seed3 | dev | 150 | 0.024 | -0.006 | 0.054 | -0.0078 | -0.0115 | -0.0045 |
| U-hist30 | 3 | subhi_monotone seed3 | test | 84 | -0.006 | -0.053 | 0.045 | -0.0081 | -0.0126 | -0.0036 |
| U-hist30 | 3 | stage1:U-roll seed3 | test | 84 | -0.038 | -0.100 | 0.010 | +0.0054 | +0.0007 | +0.0099 |
| U-hist30 | 3 | stage1:M-roll seed3 | test | 84 | -0.013 | -0.056 | 0.039 | -0.0071 | -0.0117 | -0.0026 |
| U-hist30 | 4 | subhi_monotone seed4 | dev | 150 | 0.055 | 0.024 | 0.088 | -0.0115 | -0.0170 | -0.0067 |
| U-hist30 | 4 | stage1:U-roll seed4 | dev | 150 | 0.019 | -0.043 | 0.074 | -0.0047 | -0.0116 | +0.0010 |
| U-hist30 | 4 | stage1:M-roll seed4 | dev | 150 | 0.054 | 0.025 | 0.090 | -0.0115 | -0.0171 | -0.0066 |
| U-hist30 | 4 | subhi_monotone seed4 | test | 84 | 0.023 | -0.009 | 0.062 | -0.0122 | -0.0172 | -0.0072 |
| U-hist30 | 4 | stage1:U-roll seed4 | test | 84 | -0.010 | -0.054 | 0.033 | -0.0012 | -0.0064 | +0.0043 |
| U-hist30 | 4 | stage1:M-roll seed4 | test | 84 | 0.017 | -0.011 | 0.053 | -0.0126 | -0.0181 | -0.0070 |
| U-hist30 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.055 | 0.025 | 0.090 | -0.0117 | -0.0166 | -0.0075 |
| U-hist30 | ensemble | stage1:U-roll ensemble | dev | 150 | 0.003 | -0.051 | 0.044 | -0.0031 | -0.0079 | +0.0009 |
| U-hist30 | ensemble | stage1:M-roll ensemble | dev | 150 | 0.053 | 0.023 | 0.089 | -0.0115 | -0.0164 | -0.0074 |
| U-hist30 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.022 | -0.015 | 0.071 | -0.0130 | -0.0178 | -0.0083 |
| U-hist30 | ensemble | stage1:U-roll ensemble | test | 84 | -0.020 | -0.060 | 0.015 | +0.0005 | -0.0041 | +0.0051 |
| U-hist30 | ensemble | stage1:M-roll ensemble | test | 84 | 0.017 | -0.016 | 0.053 | -0.0129 | -0.0179 | -0.0079 |
| U-roll-w2 | 0 | subhi_monotone seed0 | dev | 150 | 0.056 | 0.012 | 0.118 | -0.0085 | -0.0132 | -0.0039 |
| U-roll-w2 | 0 | stage1:U-roll seed0 | dev | 150 | 0.038 | 0.012 | 0.079 | -0.0026 | -0.0050 | -0.0005 |
| U-roll-w2 | 0 | stage1:M-roll seed0 | dev | 150 | 0.060 | 0.012 | 0.123 | -0.0087 | -0.0136 | -0.0039 |
| U-roll-w2 | 0 | subhi_monotone seed0 | test | 84 | 0.034 | 0.000 | 0.075 | -0.0123 | -0.0162 | -0.0081 |
| U-roll-w2 | 0 | stage1:U-roll seed0 | test | 84 | 0.009 | -0.004 | 0.028 | -0.0010 | -0.0031 | +0.0013 |
| U-roll-w2 | 0 | stage1:M-roll seed0 | test | 84 | 0.041 | 0.006 | 0.085 | -0.0120 | -0.0163 | -0.0076 |
| U-roll-w2 | 1 | subhi_monotone seed1 | dev | 150 | 0.043 | -0.011 | 0.107 | -0.0064 | -0.0111 | -0.0018 |
| U-roll-w2 | 1 | stage1:U-roll seed1 | dev | 150 | -0.018 | -0.053 | 0.014 | +0.0020 | -0.0022 | +0.0056 |
| U-roll-w2 | 1 | stage1:M-roll seed1 | dev | 150 | 0.032 | -0.014 | 0.084 | -0.0062 | -0.0108 | -0.0016 |
| U-roll-w2 | 1 | subhi_monotone seed1 | test | 84 | -0.004 | -0.069 | 0.060 | -0.0077 | -0.0128 | -0.0026 |
| U-roll-w2 | 1 | stage1:U-roll seed1 | test | 84 | -0.033 | -0.078 | 0.003 | +0.0045 | +0.0017 | +0.0073 |
| U-roll-w2 | 1 | stage1:M-roll seed1 | test | 84 | -0.016 | -0.075 | 0.038 | -0.0078 | -0.0131 | -0.0027 |
| U-roll-w2 | 2 | subhi_monotone seed2 | dev | 150 | 0.033 | -0.009 | 0.083 | -0.0054 | -0.0091 | -0.0017 |
| U-roll-w2 | 2 | stage1:U-roll seed2 | dev | 150 | 0.001 | -0.018 | 0.017 | +0.0006 | -0.0014 | +0.0025 |
| U-roll-w2 | 2 | stage1:M-roll seed2 | dev | 150 | 0.034 | -0.006 | 0.081 | -0.0055 | -0.0096 | -0.0015 |
| U-roll-w2 | 2 | subhi_monotone seed2 | test | 84 | -0.010 | -0.071 | 0.052 | -0.0070 | -0.0118 | -0.0020 |
| U-roll-w2 | 2 | stage1:U-roll seed2 | test | 84 | -0.017 | -0.038 | 0.007 | +0.0014 | -0.0015 | +0.0041 |
| U-roll-w2 | 2 | stage1:M-roll seed2 | test | 84 | -0.010 | -0.065 | 0.041 | -0.0073 | -0.0121 | -0.0025 |
| U-roll-w2 | 3 | subhi_monotone seed3 | dev | 150 | 0.053 | -0.001 | 0.124 | -0.0086 | -0.0146 | -0.0027 |
| U-roll-w2 | 3 | stage1:U-roll seed3 | dev | 150 | -0.015 | -0.039 | 0.005 | +0.0018 | +0.0001 | +0.0040 |
| U-roll-w2 | 3 | stage1:M-roll seed3 | dev | 150 | 0.042 | -0.008 | 0.105 | -0.0076 | -0.0137 | -0.0015 |
| U-roll-w2 | 3 | subhi_monotone seed3 | test | 84 | 0.043 | -0.004 | 0.096 | -0.0145 | -0.0196 | -0.0092 |
| U-roll-w2 | 3 | stage1:U-roll seed3 | test | 84 | 0.011 | -0.005 | 0.025 | -0.0010 | -0.0029 | +0.0010 |
| U-roll-w2 | 3 | stage1:M-roll seed3 | test | 84 | 0.037 | -0.007 | 0.087 | -0.0135 | -0.0186 | -0.0079 |
| U-roll-w2 | 4 | subhi_monotone seed4 | dev | 150 | -0.016 | -0.065 | 0.047 | -0.0006 | -0.0041 | +0.0031 |
| U-roll-w2 | 4 | stage1:U-roll seed4 | dev | 150 | -0.052 | -0.089 | -0.021 | +0.0062 | +0.0014 | +0.0108 |
| U-roll-w2 | 4 | stage1:M-roll seed4 | dev | 150 | -0.017 | -0.063 | 0.046 | -0.0006 | -0.0038 | +0.0030 |
| U-roll-w2 | 4 | subhi_monotone seed4 | test | 84 | 0.038 | 0.002 | 0.079 | -0.0042 | -0.0084 | -0.0006 |
| U-roll-w2 | 4 | stage1:U-roll seed4 | test | 84 | 0.006 | -0.022 | 0.030 | +0.0068 | -0.0008 | +0.0139 |
| U-roll-w2 | 4 | stage1:M-roll seed4 | test | 84 | 0.033 | -0.000 | 0.069 | -0.0047 | -0.0084 | -0.0014 |
| U-roll-w2 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.047 | 0.005 | 0.099 | -0.0068 | -0.0109 | -0.0027 |
| U-roll-w2 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.006 | -0.015 | 0.002 | +0.0017 | +0.0001 | +0.0033 |
| U-roll-w2 | ensemble | stage1:M-roll ensemble | dev | 150 | 0.045 | 0.004 | 0.094 | -0.0067 | -0.0108 | -0.0026 |
| U-roll-w2 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.038 | -0.000 | 0.085 | -0.0101 | -0.0139 | -0.0066 |
| U-roll-w2 | ensemble | stage1:U-roll ensemble | test | 84 | -0.004 | -0.016 | 0.009 | +0.0034 | +0.0015 | +0.0053 |
| U-roll-w2 | ensemble | stage1:M-roll ensemble | test | 84 | 0.033 | -0.002 | 0.070 | -0.0100 | -0.0139 | -0.0064 |
| U-roll-h150 | 0 | subhi_monotone seed0 | dev | 150 | 0.043 | -0.007 | 0.103 | -0.0075 | -0.0140 | -0.0013 |
| U-roll-h150 | 0 | stage1:U-roll seed0 | dev | 150 | 0.025 | -0.022 | 0.078 | -0.0016 | -0.0053 | +0.0021 |
| U-roll-h150 | 0 | stage1:M-roll seed0 | dev | 150 | 0.047 | -0.004 | 0.109 | -0.0076 | -0.0144 | -0.0009 |
| U-roll-h150 | 0 | subhi_monotone seed0 | test | 84 | 0.023 | -0.009 | 0.060 | -0.0117 | -0.0156 | -0.0076 |
| U-roll-h150 | 0 | stage1:U-roll seed0 | test | 84 | -0.002 | -0.021 | 0.014 | -0.0004 | -0.0021 | +0.0015 |
| U-roll-h150 | 0 | stage1:M-roll seed0 | test | 84 | 0.031 | -0.003 | 0.069 | -0.0114 | -0.0155 | -0.0072 |
| U-roll-h150 | 1 | subhi_monotone seed1 | dev | 150 | 0.040 | 0.001 | 0.095 | -0.0043 | -0.0079 | -0.0007 |
| U-roll-h150 | 1 | stage1:U-roll seed1 | dev | 150 | -0.021 | -0.044 | 0.000 | +0.0041 | -0.0000 | +0.0078 |
| U-roll-h150 | 1 | stage1:M-roll seed1 | dev | 150 | 0.029 | -0.000 | 0.070 | -0.0040 | -0.0073 | -0.0007 |
| U-roll-h150 | 1 | subhi_monotone seed1 | test | 84 | 0.022 | -0.027 | 0.077 | -0.0057 | -0.0098 | -0.0019 |
| U-roll-h150 | 1 | stage1:U-roll seed1 | test | 84 | -0.006 | -0.033 | 0.020 | +0.0064 | +0.0035 | +0.0094 |
| U-roll-h150 | 1 | stage1:M-roll seed1 | test | 84 | 0.010 | -0.032 | 0.055 | -0.0058 | -0.0095 | -0.0022 |
| U-roll-h150 | 2 | subhi_monotone seed2 | dev | 150 | 0.038 | 0.005 | 0.082 | -0.0053 | -0.0090 | -0.0018 |
| U-roll-h150 | 2 | stage1:U-roll seed2 | dev | 150 | 0.005 | -0.017 | 0.027 | +0.0007 | -0.0009 | +0.0024 |
| U-roll-h150 | 2 | stage1:M-roll seed2 | dev | 150 | 0.038 | 0.008 | 0.081 | -0.0055 | -0.0094 | -0.0015 |
| U-roll-h150 | 2 | subhi_monotone seed2 | test | 84 | 0.029 | -0.012 | 0.075 | -0.0098 | -0.0140 | -0.0053 |
| U-roll-h150 | 2 | stage1:U-roll seed2 | test | 84 | 0.021 | -0.002 | 0.041 | -0.0014 | -0.0040 | +0.0012 |
| U-roll-h150 | 2 | stage1:M-roll seed2 | test | 84 | 0.028 | -0.009 | 0.060 | -0.0100 | -0.0142 | -0.0058 |
| U-roll-h150 | 3 | subhi_monotone seed3 | dev | 150 | 0.062 | 0.016 | 0.123 | -0.0079 | -0.0124 | -0.0036 |
| U-roll-h150 | 3 | stage1:U-roll seed3 | dev | 150 | -0.007 | -0.031 | 0.016 | +0.0025 | -0.0009 | +0.0059 |
| U-roll-h150 | 3 | stage1:M-roll seed3 | dev | 150 | 0.050 | 0.012 | 0.104 | -0.0069 | -0.0112 | -0.0028 |
| U-roll-h150 | 3 | subhi_monotone seed3 | test | 84 | 0.023 | -0.026 | 0.086 | -0.0069 | -0.0123 | -0.0017 |
| U-roll-h150 | 3 | stage1:U-roll seed3 | test | 84 | -0.009 | -0.037 | 0.014 | +0.0066 | +0.0019 | +0.0114 |
| U-roll-h150 | 3 | stage1:M-roll seed3 | test | 84 | 0.016 | -0.030 | 0.077 | -0.0059 | -0.0108 | -0.0011 |
| U-roll-h150 | 4 | subhi_monotone seed4 | dev | 150 | 0.049 | 0.009 | 0.101 | -0.0065 | -0.0108 | -0.0023 |
| U-roll-h150 | 4 | stage1:U-roll seed4 | dev | 150 | 0.013 | -0.027 | 0.057 | +0.0003 | -0.0051 | +0.0051 |
| U-roll-h150 | 4 | stage1:M-roll seed4 | dev | 150 | 0.048 | 0.011 | 0.101 | -0.0065 | -0.0106 | -0.0026 |
| U-roll-h150 | 4 | subhi_monotone seed4 | test | 84 | 0.021 | -0.016 | 0.064 | -0.0068 | -0.0117 | -0.0028 |
| U-roll-h150 | 4 | stage1:U-roll seed4 | test | 84 | -0.011 | -0.036 | 0.013 | +0.0042 | -0.0021 | +0.0101 |
| U-roll-h150 | 4 | stage1:M-roll seed4 | test | 84 | 0.015 | -0.018 | 0.056 | -0.0073 | -0.0116 | -0.0033 |
| U-roll-h150 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.049 | 0.012 | 0.099 | -0.0071 | -0.0112 | -0.0031 |
| U-roll-h150 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.003 | -0.019 | 0.012 | +0.0015 | -0.0003 | +0.0032 |
| U-roll-h150 | ensemble | stage1:M-roll ensemble | dev | 150 | 0.047 | 0.013 | 0.094 | -0.0069 | -0.0109 | -0.0029 |
| U-roll-h150 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.030 | -0.008 | 0.079 | -0.0091 | -0.0130 | -0.0054 |
| U-roll-h150 | ensemble | stage1:U-roll ensemble | test | 84 | -0.012 | -0.033 | 0.008 | +0.0044 | +0.0020 | +0.0070 |
| U-roll-h150 | ensemble | stage1:M-roll ensemble | test | 84 | 0.025 | -0.009 | 0.062 | -0.0090 | -0.0127 | -0.0055 |

Per-controller paired results: `paired_summary.csv`, `paired_bootstrap.json`. Per-pair predictions: `predictions/`.
