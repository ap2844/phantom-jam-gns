# Stage 2 summary

Config: `Configs/stage5/candidates.toml`. Stateful canonical numpy replay (events_v4), Stage-0 score function, n_boot=1000 (CIs) / 1000 (paired). Splits: train, val, dev = train+val (model-selection score), test (all reported).
dev/train/val events are in-sample for the acceleration objective; the closed-loop D is not a training target.
Pre-history = recorded past samples before window_start; cold-start counts: `cold_start_counts.json`.

## Seed-mean of per-seed scores, split = dev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.776 | 0.768 | 0.784 | 0.0615 | 0.778 | 0.0614 |
| cf-GRU64 | 5 | 0.781 | 0.737 | 0.813 | 0.0637 | 0.741 | 0.0595 |
| cf-LSTM64 | 5 | 0.826 | 0.787 | 0.867 | 0.0507 | 0.847 | 0.0473 |
| cf-MLP-jac | 5 | 0.824 | 0.814 | 0.836 | 0.0541 | 0.830 | 0.0537 |
| U-roll-soft0.1 | 5 | 0.825 | 0.811 | 0.838 | 0.0545 | 0.830 | 0.0539 |
| U-roll-soft1 | 5 | 0.830 | 0.829 | 0.831 | 0.0546 | 0.830 | 0.0544 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.869 | 0.867 | 0.879 | 0.0523 | 0.867 | 0.0523 |
| cf-GRU64 | 5 | 0.559 | 0.127 | 0.806 | 0.0585 | 0.515 | 0.0525 |
| cf-LSTM64 | 5 | 0.658 | 0.370 | 0.867 | 0.0550 | 0.770 | 0.0523 |
| cf-MLP-jac | 5 | 0.767 | 0.588 | 0.939 | 0.0564 | 0.721 | 0.0559 |
| U-roll-soft0.1 | 5 | 0.753 | 0.697 | 0.806 | 0.0491 | 0.770 | 0.0468 |
| U-roll-soft1 | 5 | 0.758 | 0.697 | 0.818 | 0.0468 | 0.758 | 0.0467 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.705 | 0.692 | 0.714 | 0.0645 | 0.708 | 0.0643 |
| cf-GRU64 | 5 | 0.754 | 0.713 | 0.778 | 0.0594 | 0.778 | 0.0552 |
| cf-LSTM64 | 5 | 0.781 | 0.729 | 0.840 | 0.0531 | 0.806 | 0.0498 |
| cf-MLP-jac | 5 | 0.805 | 0.793 | 0.819 | 0.0540 | 0.813 | 0.0538 |
| U-roll-soft0.1 | 5 | 0.794 | 0.778 | 0.810 | 0.0554 | 0.796 | 0.0549 |
| U-roll-soft1 | 5 | 0.791 | 0.787 | 0.794 | 0.0558 | 0.791 | 0.0556 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.948 | 0.937 | 0.951 | 0.0376 | 0.951 | 0.0376 |
| cf-GRU64 | 5 | 0.754 | 0.098 | 0.972 | 0.1142 | 0.196 | 0.1108 |
| cf-LSTM64 | 5 | 0.961 | 0.909 | 0.986 | 0.0222 | 1.000 | 0.0159 |
| cf-MLP-jac | 5 | 0.691 | 0.636 | 0.762 | 0.0523 | 0.706 | 0.0511 |
| U-roll-soft0.1 | 5 | 0.839 | 0.685 | 0.930 | 0.0496 | 0.860 | 0.0489 |
| U-roll-soft1 | 5 | 0.895 | 0.853 | 0.944 | 0.0480 | 0.881 | 0.0478 |

## Seed-mean of per-seed scores, split = test

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.852 | 0.843 | 0.859 | 0.0534 | 0.851 | 0.0534 |
| cf-GRU64 | 5 | 0.273 | -0.028 | 0.732 | 0.1436 | -0.058 | 0.1393 |
| cf-LSTM64 | 5 | 0.649 | 0.276 | 0.791 | 0.1805 | 0.820 | 0.1200 |
| cf-MLP-jac | 5 | 0.859 | 0.849 | 0.868 | 0.0464 | 0.863 | 0.0444 |
| U-roll-soft0.1 | 5 | 0.867 | 0.852 | 0.880 | 0.0439 | 0.878 | 0.0426 |
| U-roll-soft1 | 5 | 0.875 | 0.873 | 0.878 | 0.0435 | 0.877 | 0.0430 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.877 | 0.865 | 0.885 | 0.0294 | 0.865 | 0.0293 |
| cf-GRU64 | 5 | 0.019 | -0.394 | 0.476 | 0.4990 | -0.353 | 0.4952 |
| cf-LSTM64 | 5 | 0.264 | 0.088 | 0.488 | 0.7459 | 0.038 | 0.4424 |
| cf-MLP-jac | 5 | 0.859 | 0.821 | 0.894 | 0.0446 | 0.879 | 0.0373 |
| U-roll-soft0.1 | 5 | 0.898 | 0.868 | 0.918 | 0.0320 | 0.915 | 0.0301 |
| U-roll-soft1 | 5 | 0.897 | 0.879 | 0.912 | 0.0291 | 0.891 | 0.0282 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.727 | 0.711 | 0.742 | 0.0600 | 0.727 | 0.0600 |
| cf-GRU64 | 5 | 0.657 | 0.528 | 0.755 | 0.0517 | 0.702 | 0.0474 |
| cf-LSTM64 | 5 | 0.626 | 0.446 | 0.719 | 0.0506 | 0.686 | 0.0472 |
| cf-MLP-jac | 5 | 0.818 | 0.810 | 0.824 | 0.0425 | 0.819 | 0.0420 |
| U-roll-soft0.1 | 5 | 0.802 | 0.790 | 0.815 | 0.0433 | 0.809 | 0.0428 |
| U-roll-soft1 | 5 | 0.803 | 0.795 | 0.807 | 0.0445 | 0.805 | 0.0444 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subhi_monotone | 5 | 0.924 | 0.905 | 0.952 | 0.0517 | 0.905 | 0.0517 |
| cf-GRU64 | 5 | 0.600 | -0.214 | 0.905 | 0.1219 | -0.167 | 0.1174 |
| cf-LSTM64 | 5 | 0.933 | 0.857 | 0.976 | 0.0246 | 1.000 | 0.0204 |
| cf-MLP-jac | 5 | 0.462 | 0.452 | 0.476 | 0.0791 | 0.476 | 0.0766 |
| U-roll-soft0.1 | 5 | 0.738 | 0.476 | 0.833 | 0.0718 | 0.857 | 0.0665 |
| U-roll-soft1 | 5 | 0.805 | 0.762 | 0.833 | 0.0648 | 0.833 | 0.0624 |

## Paired bootstrap, pooled (model - comparator)

| model_config | seed | comparator | split | n_pairs | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cf-GRU64 | 0 | subhi_monotone seed0 | dev | 150 | 0.002 | -0.034 | 0.038 | -0.0037 | -0.0078 | +0.0004 |
| cf-GRU64 | 0 | stage1:U-roll seed0 | dev | 150 | -0.016 | -0.080 | 0.036 | +0.0023 | -0.0014 | +0.0059 |
| cf-GRU64 | 0 | subhi_monotone seed0 | test | 84 | -0.393 | -0.731 | -0.114 | +0.0345 | -0.0008 | +0.0845 |
| cf-GRU64 | 0 | stage1:U-roll seed0 | test | 84 | -0.418 | -0.770 | -0.145 | +0.0458 | +0.0107 | +0.0950 |
| cf-GRU64 | 0 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.413 | -0.749 | -0.142 | +0.0391 | +0.0034 | +0.0909 |
| cf-GRU64 | 1 | subhi_monotone seed1 | dev | 150 | -0.035 | -0.092 | 0.029 | +0.0275 | +0.0203 | +0.0353 |
| cf-GRU64 | 1 | stage1:U-roll seed1 | dev | 150 | -0.097 | -0.156 | -0.040 | +0.0359 | +0.0301 | +0.0411 |
| cf-GRU64 | 1 | subhi_monotone seed1 | test | 84 | -0.751 | -0.875 | -0.643 | +0.1337 | +0.1058 | +0.1766 |
| cf-GRU64 | 1 | stage1:U-roll seed1 | test | 84 | -0.779 | -0.908 | -0.664 | +0.1459 | +0.1197 | +0.1890 |
| cf-GRU64 | 1 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.784 | -0.914 | -0.670 | +0.1388 | +0.1101 | +0.1837 |
| cf-GRU64 | 2 | subhi_monotone seed2 | dev | 150 | -0.014 | -0.070 | 0.035 | +0.0020 | -0.0017 | +0.0057 |
| cf-GRU64 | 2 | stage1:U-roll seed2 | dev | 150 | -0.046 | -0.126 | 0.015 | +0.0080 | +0.0025 | +0.0141 |
| cf-GRU64 | 2 | subhi_monotone seed2 | test | 84 | -0.884 | -0.977 | -0.768 | +0.1552 | +0.1338 | +0.1751 |
| cf-GRU64 | 2 | stage1:U-roll seed2 | test | 84 | -0.891 | -0.985 | -0.782 | +0.1636 | +0.1419 | +0.1834 |
| cf-GRU64 | 2 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.907 | -0.999 | -0.801 | +0.1603 | +0.1387 | +0.1813 |
| cf-GRU64 | 3 | subhi_monotone seed3 | dev | 150 | 0.045 | 0.001 | 0.090 | -0.0087 | -0.0152 | -0.0023 |
| cf-GRU64 | 3 | stage1:U-roll seed3 | dev | 150 | -0.024 | -0.068 | 0.007 | +0.0017 | -0.0020 | +0.0052 |
| cf-GRU64 | 3 | subhi_monotone seed3 | test | 84 | -0.111 | -0.224 | 0.013 | +0.0016 | -0.0149 | +0.0219 |
| cf-GRU64 | 3 | stage1:U-roll seed3 | test | 84 | -0.143 | -0.251 | -0.040 | +0.0151 | +0.0003 | +0.0340 |
| cf-GRU64 | 3 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.147 | -0.250 | -0.050 | +0.0076 | -0.0089 | +0.0267 |
| cf-GRU64 | 4 | subhi_monotone seed4 | dev | 150 | 0.024 | -0.015 | 0.061 | -0.0062 | -0.0113 | -0.0006 |
| cf-GRU64 | 4 | stage1:U-roll seed4 | dev | 150 | -0.012 | -0.072 | 0.039 | +0.0006 | -0.0046 | +0.0059 |
| cf-GRU64 | 4 | subhi_monotone seed4 | test | 84 | -0.758 | -0.871 | -0.661 | +0.1260 | +0.0943 | +0.1603 |
| cf-GRU64 | 4 | stage1:U-roll seed4 | test | 84 | -0.791 | -0.911 | -0.688 | +0.1370 | +0.1049 | +0.1723 |
| cf-GRU64 | 4 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.778 | -0.894 | -0.672 | +0.1304 | +0.0980 | +0.1647 |
| cf-GRU64 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | -0.038 | -0.087 | 0.014 | -0.0019 | -0.0066 | +0.0031 |
| cf-GRU64 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.090 | -0.152 | -0.034 | +0.0066 | +0.0027 | +0.0104 |
| cf-GRU64 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.910 | -0.984 | -0.820 | +0.0860 | +0.0648 | +0.1082 |
| cf-GRU64 | ensemble | stage1:U-roll ensemble | test | 84 | -0.952 | -1.032 | -0.865 | +0.0995 | +0.0790 | +0.1220 |
| cf-GRU64 | ensemble | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.937 | -1.022 | -0.844 | +0.0910 | +0.0692 | +0.1150 |
| cf-LSTM64 | 0 | subhi_monotone seed0 | dev | 150 | 0.010 | -0.031 | 0.046 | -0.0074 | -0.0122 | -0.0031 |
| cf-LSTM64 | 0 | stage1:U-roll seed0 | dev | 150 | -0.008 | -0.076 | 0.045 | -0.0015 | -0.0052 | +0.0019 |
| cf-LSTM64 | 0 | subhi_monotone seed0 | test | 84 | -0.069 | -0.165 | 0.008 | +0.1454 | +0.0995 | +0.1842 |
| cf-LSTM64 | 0 | stage1:U-roll seed0 | test | 84 | -0.093 | -0.191 | -0.030 | +0.1567 | +0.1109 | +0.1948 |
| cf-LSTM64 | 0 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.088 | -0.191 | -0.030 | +0.1501 | +0.1056 | +0.1882 |
| cf-LSTM64 | 1 | subhi_monotone seed1 | dev | 150 | 0.082 | 0.032 | 0.142 | -0.0127 | -0.0183 | -0.0073 |
| cf-LSTM64 | 1 | stage1:U-roll seed1 | dev | 150 | 0.021 | -0.010 | 0.047 | -0.0043 | -0.0084 | -0.0006 |
| cf-LSTM64 | 1 | subhi_monotone seed1 | test | 84 | -0.093 | -0.226 | 0.036 | +0.1574 | +0.1082 | +0.1891 |
| cf-LSTM64 | 1 | stage1:U-roll seed1 | test | 84 | -0.122 | -0.248 | -0.000 | +0.1696 | +0.1208 | +0.1998 |
| cf-LSTM64 | 1 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.127 | -0.244 | -0.020 | +0.1625 | +0.1159 | +0.1920 |
| cf-LSTM64 | 2 | subhi_monotone seed2 | dev | 150 | 0.008 | -0.043 | 0.052 | -0.0084 | -0.0126 | -0.0045 |
| cf-LSTM64 | 2 | stage1:U-roll seed2 | dev | 150 | -0.025 | -0.116 | 0.040 | -0.0024 | -0.0081 | +0.0031 |
| cf-LSTM64 | 2 | subhi_monotone seed2 | test | 84 | -0.580 | -0.790 | -0.372 | +0.0989 | +0.0406 | +0.1558 |
| cf-LSTM64 | 2 | stage1:U-roll seed2 | test | 84 | -0.587 | -0.801 | -0.377 | +0.1073 | +0.0486 | +0.1628 |
| cf-LSTM64 | 2 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.603 | -0.813 | -0.400 | +0.1040 | +0.0459 | +0.1611 |
| cf-LSTM64 | 3 | subhi_monotone seed3 | dev | 150 | 0.063 | 0.026 | 0.106 | -0.0110 | -0.0161 | -0.0055 |
| cf-LSTM64 | 3 | stage1:U-roll seed3 | dev | 150 | -0.005 | -0.046 | 0.023 | -0.0006 | -0.0049 | +0.0032 |
| cf-LSTM64 | 3 | subhi_monotone seed3 | test | 84 | -0.135 | -0.211 | -0.076 | +0.0946 | +0.0342 | +0.1573 |
| cf-LSTM64 | 3 | stage1:U-roll seed3 | test | 84 | -0.167 | -0.252 | -0.119 | +0.1081 | +0.0481 | +0.1701 |
| cf-LSTM64 | 3 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.171 | -0.255 | -0.119 | +0.1005 | +0.0420 | +0.1616 |
| cf-LSTM64 | 4 | subhi_monotone seed4 | dev | 150 | 0.083 | 0.043 | 0.139 | -0.0144 | -0.0213 | -0.0077 |
| cf-LSTM64 | 4 | stage1:U-roll seed4 | dev | 150 | 0.048 | 0.004 | 0.094 | -0.0076 | -0.0142 | -0.0013 |
| cf-LSTM64 | 4 | subhi_monotone seed4 | test | 84 | -0.142 | -0.241 | -0.019 | +0.1393 | +0.0831 | +0.1909 |
| cf-LSTM64 | 4 | stage1:U-roll seed4 | test | 84 | -0.175 | -0.273 | -0.056 | +0.1503 | +0.0934 | +0.2010 |
| cf-LSTM64 | 4 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.162 | -0.253 | -0.046 | +0.1437 | +0.0885 | +0.1941 |
| cf-LSTM64 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.069 | 0.036 | 0.105 | -0.0141 | -0.0188 | -0.0092 |
| cf-LSTM64 | ensemble | stage1:U-roll ensemble | dev | 150 | 0.016 | -0.025 | 0.048 | -0.0056 | -0.0094 | -0.0021 |
| cf-LSTM64 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | -0.031 | -0.079 | 0.026 | +0.0666 | +0.0321 | +0.0931 |
| cf-LSTM64 | ensemble | stage1:U-roll ensemble | test | 84 | -0.073 | -0.108 | -0.043 | +0.0801 | +0.0467 | +0.1054 |
| cf-LSTM64 | ensemble | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.059 | -0.090 | -0.034 | +0.0716 | +0.0394 | +0.0968 |
| cf-MLP-jac | 0 | subhi_monotone seed0 | dev | 150 | 0.053 | 0.002 | 0.116 | -0.0085 | -0.0137 | -0.0034 |
| cf-MLP-jac | 0 | stage1:U-roll seed0 | dev | 150 | 0.035 | 0.013 | 0.066 | -0.0026 | -0.0048 | -0.0004 |
| cf-MLP-jac | 0 | subhi_monotone seed0 | test | 84 | 0.004 | -0.040 | 0.049 | -0.0105 | -0.0153 | -0.0057 |
| cf-MLP-jac | 0 | stage1:U-roll seed0 | test | 84 | -0.021 | -0.053 | 0.014 | +0.0008 | -0.0025 | +0.0043 |
| cf-MLP-jac | 0 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.016 | -0.039 | 0.009 | -0.0058 | -0.0105 | -0.0008 |
| cf-MLP-jac | 1 | subhi_monotone seed1 | dev | 150 | 0.064 | 0.007 | 0.133 | -0.0098 | -0.0160 | -0.0036 |
| cf-MLP-jac | 1 | stage1:U-roll seed1 | dev | 150 | 0.002 | -0.026 | 0.026 | -0.0014 | -0.0049 | +0.0015 |
| cf-MLP-jac | 1 | subhi_monotone seed1 | test | 84 | 0.018 | -0.037 | 0.081 | -0.0093 | -0.0140 | -0.0044 |
| cf-MLP-jac | 1 | stage1:U-roll seed1 | test | 84 | -0.010 | -0.044 | 0.024 | +0.0029 | +0.0012 | +0.0047 |
| cf-MLP-jac | 1 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.016 | -0.053 | 0.020 | -0.0042 | -0.0091 | +0.0010 |
| cf-MLP-jac | 2 | subhi_monotone seed2 | dev | 150 | 0.033 | -0.021 | 0.095 | -0.0064 | -0.0114 | -0.0014 |
| cf-MLP-jac | 2 | stage1:U-roll seed2 | dev | 150 | 0.001 | -0.029 | 0.026 | -0.0004 | -0.0025 | +0.0017 |
| cf-MLP-jac | 2 | subhi_monotone seed2 | test | 84 | -0.004 | -0.072 | 0.072 | -0.0080 | -0.0140 | -0.0018 |
| cf-MLP-jac | 2 | stage1:U-roll seed2 | test | 84 | -0.011 | -0.043 | 0.023 | +0.0004 | -0.0037 | +0.0042 |
| cf-MLP-jac | 2 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.027 | -0.076 | 0.020 | -0.0030 | -0.0087 | +0.0029 |
| cf-MLP-jac | 3 | subhi_monotone seed3 | dev | 150 | 0.046 | -0.010 | 0.118 | -0.0067 | -0.0116 | -0.0016 |
| cf-MLP-jac | 3 | stage1:U-roll seed3 | dev | 150 | -0.022 | -0.046 | -0.001 | +0.0037 | +0.0008 | +0.0063 |
| cf-MLP-jac | 3 | subhi_monotone seed3 | test | 84 | 0.006 | -0.059 | 0.075 | -0.0082 | -0.0144 | -0.0022 |
| cf-MLP-jac | 3 | stage1:U-roll seed3 | test | 84 | -0.026 | -0.069 | 0.008 | +0.0053 | +0.0005 | +0.0099 |
| cf-MLP-jac | 3 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.030 | -0.081 | 0.012 | -0.0022 | -0.0071 | +0.0029 |
| cf-MLP-jac | 4 | subhi_monotone seed4 | dev | 150 | 0.039 | -0.003 | 0.093 | -0.0059 | -0.0102 | -0.0012 |
| cf-MLP-jac | 4 | stage1:U-roll seed4 | dev | 150 | 0.003 | -0.024 | 0.035 | +0.0009 | -0.0035 | +0.0048 |
| cf-MLP-jac | 4 | subhi_monotone seed4 | test | 84 | 0.009 | -0.033 | 0.052 | +0.0009 | -0.0054 | +0.0066 |
| cf-MLP-jac | 4 | stage1:U-roll seed4 | test | 84 | -0.024 | -0.042 | -0.004 | +0.0119 | +0.0053 | +0.0172 |
| cf-MLP-jac | 4 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.011 | -0.039 | 0.020 | +0.0053 | -0.0002 | +0.0109 |
| cf-MLP-jac | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.052 | 0.003 | 0.113 | -0.0077 | -0.0126 | -0.0028 |
| cf-MLP-jac | ensemble | stage1:U-roll ensemble | dev | 150 | -0.000 | -0.021 | 0.018 | +0.0008 | -0.0009 | +0.0024 |
| cf-MLP-jac | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.012 | -0.042 | 0.073 | -0.0090 | -0.0138 | -0.0041 |
| cf-MLP-jac | ensemble | stage1:U-roll ensemble | test | 84 | -0.030 | -0.068 | 0.010 | +0.0046 | +0.0013 | +0.0078 |
| cf-MLP-jac | ensemble | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.015 | -0.048 | 0.020 | -0.0039 | -0.0085 | +0.0006 |
| U-roll-soft0.1 | 0 | subhi_monotone seed0 | dev | 150 | 0.036 | 0.001 | 0.077 | -0.0046 | -0.0078 | -0.0012 |
| U-roll-soft0.1 | 0 | stage1:U-roll seed0 | dev | 150 | 0.018 | -0.005 | 0.044 | +0.0013 | -0.0002 | +0.0030 |
| U-roll-soft0.1 | 0 | subhi_monotone seed0 | test | 84 | 0.012 | -0.021 | 0.046 | -0.0070 | -0.0099 | -0.0040 |
| U-roll-soft0.1 | 0 | stage1:U-roll seed0 | test | 84 | -0.013 | -0.040 | 0.013 | +0.0043 | +0.0021 | +0.0067 |
| U-roll-soft0.1 | 0 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.008 | -0.029 | 0.015 | -0.0024 | -0.0063 | +0.0020 |
| U-roll-soft0.1 | 1 | subhi_monotone seed1 | dev | 150 | 0.066 | 0.015 | 0.128 | -0.0089 | -0.0148 | -0.0033 |
| U-roll-soft0.1 | 1 | stage1:U-roll seed1 | dev | 150 | 0.004 | -0.015 | 0.022 | -0.0005 | -0.0028 | +0.0016 |
| U-roll-soft0.1 | 1 | subhi_monotone seed1 | test | 84 | 0.020 | -0.014 | 0.065 | -0.0101 | -0.0139 | -0.0061 |
| U-roll-soft0.1 | 1 | stage1:U-roll seed1 | test | 84 | -0.008 | -0.023 | 0.008 | +0.0021 | +0.0002 | +0.0040 |
| U-roll-soft0.1 | 1 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.013 | -0.030 | 0.000 | -0.0050 | -0.0091 | -0.0003 |
| U-roll-soft0.1 | 2 | subhi_monotone seed2 | dev | 150 | 0.029 | -0.020 | 0.086 | -0.0059 | -0.0104 | -0.0014 |
| U-roll-soft0.1 | 2 | stage1:U-roll seed2 | dev | 150 | -0.003 | -0.035 | 0.023 | +0.0001 | -0.0017 | +0.0018 |
| U-roll-soft0.1 | 2 | subhi_monotone seed2 | test | 84 | -0.004 | -0.063 | 0.059 | -0.0078 | -0.0125 | -0.0028 |
| U-roll-soft0.1 | 2 | stage1:U-roll seed2 | test | 84 | -0.011 | -0.035 | 0.017 | +0.0006 | -0.0025 | +0.0039 |
| U-roll-soft0.1 | 2 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.027 | -0.067 | 0.012 | -0.0027 | -0.0077 | +0.0024 |
| U-roll-soft0.1 | 3 | subhi_monotone seed3 | dev | 150 | 0.066 | 0.019 | 0.126 | -0.0089 | -0.0140 | -0.0038 |
| U-roll-soft0.1 | 3 | stage1:U-roll seed3 | dev | 150 | -0.002 | -0.017 | 0.010 | +0.0016 | -0.0000 | +0.0031 |
| U-roll-soft0.1 | 3 | subhi_monotone seed3 | test | 84 | 0.024 | -0.014 | 0.068 | -0.0118 | -0.0163 | -0.0075 |
| U-roll-soft0.1 | 3 | stage1:U-roll seed3 | test | 84 | -0.008 | -0.023 | 0.004 | +0.0017 | +0.0002 | +0.0031 |
| U-roll-soft0.1 | 3 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.012 | -0.038 | 0.009 | -0.0059 | -0.0110 | -0.0004 |
| U-roll-soft0.1 | 4 | subhi_monotone seed4 | dev | 150 | 0.046 | 0.008 | 0.095 | -0.0069 | -0.0115 | -0.0024 |
| U-roll-soft0.1 | 4 | stage1:U-roll seed4 | dev | 150 | 0.010 | -0.023 | 0.052 | -0.0001 | -0.0057 | +0.0038 |
| U-roll-soft0.1 | 4 | subhi_monotone seed4 | test | 84 | 0.020 | -0.019 | 0.053 | -0.0109 | -0.0151 | -0.0068 |
| U-roll-soft0.1 | 4 | stage1:U-roll seed4 | test | 84 | -0.012 | -0.058 | 0.027 | +0.0001 | -0.0064 | +0.0066 |
| U-roll-soft0.1 | 4 | cf_stability_mlp_unconstrained (supplied) | test | 84 | 0.001 | -0.031 | 0.023 | -0.0065 | -0.0109 | -0.0021 |
| U-roll-soft0.1 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.052 | 0.012 | 0.101 | -0.0075 | -0.0120 | -0.0031 |
| U-roll-soft0.1 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.001 | -0.012 | 0.008 | +0.0010 | +0.0002 | +0.0018 |
| U-roll-soft0.1 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.026 | -0.007 | 0.067 | -0.0107 | -0.0143 | -0.0071 |
| U-roll-soft0.1 | ensemble | stage1:U-roll ensemble | test | 84 | -0.016 | -0.030 | -0.003 | +0.0028 | +0.0017 | +0.0039 |
| U-roll-soft0.1 | ensemble | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.001 | -0.019 | 0.016 | -0.0057 | -0.0097 | -0.0013 |
| U-roll-soft1 | 0 | subhi_monotone seed0 | dev | 150 | 0.052 | 0.019 | 0.095 | -0.0065 | -0.0099 | -0.0031 |
| U-roll-soft1 | 0 | stage1:U-roll seed0 | dev | 150 | 0.034 | 0.006 | 0.067 | -0.0006 | -0.0023 | +0.0010 |
| U-roll-soft1 | 0 | subhi_monotone seed0 | test | 84 | 0.014 | -0.019 | 0.045 | -0.0096 | -0.0125 | -0.0066 |
| U-roll-soft1 | 0 | stage1:U-roll seed0 | test | 84 | -0.011 | -0.038 | 0.013 | +0.0017 | -0.0005 | +0.0041 |
| U-roll-soft1 | 0 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.006 | -0.026 | 0.013 | -0.0049 | -0.0083 | -0.0011 |
| U-roll-soft1 | 1 | subhi_monotone seed1 | dev | 150 | 0.057 | 0.020 | 0.109 | -0.0074 | -0.0114 | -0.0034 |
| U-roll-soft1 | 1 | stage1:U-roll seed1 | dev | 150 | -0.004 | -0.026 | 0.014 | +0.0010 | -0.0018 | +0.0035 |
| U-roll-soft1 | 1 | subhi_monotone seed1 | test | 84 | 0.030 | -0.006 | 0.069 | -0.0105 | -0.0136 | -0.0075 |
| U-roll-soft1 | 1 | stage1:U-roll seed1 | test | 84 | 0.002 | -0.024 | 0.026 | +0.0017 | -0.0011 | +0.0043 |
| U-roll-soft1 | 1 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.004 | -0.031 | 0.015 | -0.0054 | -0.0091 | -0.0011 |
| U-roll-soft1 | 2 | subhi_monotone seed2 | dev | 150 | 0.049 | 0.021 | 0.088 | -0.0076 | -0.0107 | -0.0044 |
| U-roll-soft1 | 2 | stage1:U-roll seed2 | dev | 150 | 0.017 | -0.008 | 0.040 | -0.0016 | -0.0036 | +0.0007 |
| U-roll-soft1 | 2 | subhi_monotone seed2 | test | 84 | 0.017 | -0.016 | 0.055 | -0.0098 | -0.0127 | -0.0068 |
| U-roll-soft1 | 2 | stage1:U-roll seed2 | test | 84 | 0.010 | -0.016 | 0.033 | -0.0014 | -0.0048 | +0.0018 |
| U-roll-soft1 | 2 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.006 | -0.033 | 0.017 | -0.0048 | -0.0082 | -0.0007 |
| U-roll-soft1 | 3 | subhi_monotone seed3 | dev | 150 | 0.062 | 0.021 | 0.115 | -0.0078 | -0.0124 | -0.0035 |
| U-roll-soft1 | 3 | stage1:U-roll seed3 | dev | 150 | -0.006 | -0.025 | 0.008 | +0.0026 | +0.0009 | +0.0044 |
| U-roll-soft1 | 3 | subhi_monotone seed3 | test | 84 | 0.032 | -0.003 | 0.071 | -0.0115 | -0.0150 | -0.0077 |
| U-roll-soft1 | 3 | stage1:U-roll seed3 | test | 84 | -0.000 | -0.017 | 0.014 | +0.0020 | -0.0001 | +0.0043 |
| U-roll-soft1 | 3 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.004 | -0.030 | 0.016 | -0.0055 | -0.0100 | -0.0005 |
| U-roll-soft1 | 4 | subhi_monotone seed4 | dev | 150 | 0.045 | 0.016 | 0.083 | -0.0055 | -0.0088 | -0.0023 |
| U-roll-soft1 | 4 | stage1:U-roll seed4 | dev | 150 | 0.009 | -0.027 | 0.048 | +0.0013 | -0.0040 | +0.0056 |
| U-roll-soft1 | 4 | subhi_monotone seed4 | test | 84 | 0.019 | -0.011 | 0.046 | -0.0081 | -0.0103 | -0.0059 |
| U-roll-soft1 | 4 | stage1:U-roll seed4 | test | 84 | -0.014 | -0.048 | 0.013 | +0.0029 | -0.0027 | +0.0086 |
| U-roll-soft1 | 4 | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.001 | -0.026 | 0.017 | -0.0037 | -0.0069 | +0.0002 |
| U-roll-soft1 | ensemble | subhi_monotone ensemble (same seeds) | dev | 150 | 0.052 | 0.019 | 0.093 | -0.0070 | -0.0106 | -0.0033 |
| U-roll-soft1 | ensemble | stage1:U-roll ensemble | dev | 150 | -0.001 | -0.018 | 0.014 | +0.0015 | -0.0001 | +0.0032 |
| U-roll-soft1 | ensemble | subhi_monotone ensemble (same seeds) | test | 84 | 0.025 | -0.006 | 0.061 | -0.0103 | -0.0132 | -0.0074 |
| U-roll-soft1 | ensemble | stage1:U-roll ensemble | test | 84 | -0.017 | -0.037 | -0.002 | +0.0032 | +0.0011 | +0.0052 |
| U-roll-soft1 | ensemble | cf_stability_mlp_unconstrained (supplied) | test | 84 | -0.002 | -0.023 | 0.016 | -0.0053 | -0.0089 | -0.0011 |

Per-controller paired results: `paired_summary.csv`, `paired_bootstrap.json`. Per-pair predictions: `predictions/`.
