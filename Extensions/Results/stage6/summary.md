# Stage 6 summary (vehicle-conditioned models)

Config: `Configs/stage6/candidates.toml`. Vehicle-aware canonical numpy replay (events_v4), Stage-0 score function, n_boot=1000 / 1000 (paired). Splits: train, val, dev, test, `cvdev` = out-of-fold dev (stage-4 folds).

## Seed-mean of per-seed scores, split = dev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.918 | 0.908 | 0.926 | 0.0364 | 0.921 | 0.0352 |
| V-emb | 5 | 0.943 | 0.932 | 0.950 | 0.0294 | 0.948 | 0.0281 |
| V-ft | 5 | 0.945 | 0.934 | 0.954 | 0.0272 | 0.953 | 0.0251 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.707 | 0.370 | 0.903 | 0.0460 | 0.855 | 0.0449 |
| V-emb | 5 | 0.918 | 0.855 | 0.964 | 0.0390 | 0.927 | 0.0331 |
| V-ft | 5 | 0.828 | 0.745 | 0.879 | 0.0461 | 0.879 | 0.0403 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.908 | 0.901 | 0.913 | 0.0366 | 0.911 | 0.0356 |
| V-emb | 5 | 0.932 | 0.918 | 0.941 | 0.0292 | 0.937 | 0.0284 |
| V-ft | 5 | 0.941 | 0.928 | 0.946 | 0.0262 | 0.947 | 0.0248 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.944 | 0.937 | 0.951 | 0.0261 | 0.951 | 0.0230 |
| V-emb | 5 | 0.948 | 0.944 | 0.965 | 0.0236 | 0.951 | 0.0215 |
| V-ft | 5 | 0.952 | 0.916 | 0.986 | 0.0210 | 0.986 | 0.0154 |

## Seed-mean of per-seed scores, split = cvdev

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-ft | 5 | 0.843 | 0.789 | 0.873 | 0.0471 | 0.834 | 0.0459 |
| V-emb | 5 | 0.847 | 0.769 | 0.892 | 0.0454 | 0.874 | 0.0429 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-ft | 5 | 0.585 | 0.309 | 0.818 | 0.0533 | 0.515 | 0.0523 |
| V-emb | 5 | 0.794 | 0.709 | 0.915 | 0.0438 | 0.794 | 0.0430 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-ft | 5 | 0.888 | 0.879 | 0.893 | 0.0413 | 0.894 | 0.0405 |
| V-emb | 5 | 0.857 | 0.820 | 0.886 | 0.0434 | 0.877 | 0.0411 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-ft | 5 | 0.372 | -0.084 | 0.713 | 0.1035 | 0.105 | 0.0991 |
| V-emb | 5 | 0.450 | 0.077 | 0.874 | 0.0683 | 0.490 | 0.0617 |

## Seed-mean of per-seed scores, split = test

### overall

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.705 | 0.634 | 0.799 | 0.0615 | 0.766 | 0.0475 |
| V-emb | 5 | 0.911 | 0.888 | 0.922 | 0.0325 | 0.921 | 0.0309 |
| V-ft | 5 | 0.919 | 0.901 | 0.932 | 0.0291 | 0.929 | 0.0266 |

### human

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.224 | -0.215 | 0.491 | 0.1325 | 0.456 | 0.0620 |
| V-emb | 5 | 0.879 | 0.853 | 0.921 | 0.0413 | 0.900 | 0.0372 |
| V-ft | 5 | 0.903 | 0.868 | 0.944 | 0.0295 | 0.924 | 0.0257 |

### ACC-min

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.746 | 0.729 | 0.758 | 0.0465 | 0.747 | 0.0464 |
| V-emb | 5 | 0.876 | 0.866 | 0.892 | 0.0305 | 0.880 | 0.0301 |
| V-ft | 5 | 0.862 | 0.833 | 0.887 | 0.0285 | 0.871 | 0.0273 |

### ACC-max

| config_id | n_seeds | spearman_mean | spearman_min | spearman_max | mae_mean | ens_spearman | ens_mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 5 | 0.952 | 0.881 | 1.000 | 0.0316 | 1.000 | 0.0266 |
| V-emb | 5 | 0.948 | 0.881 | 0.976 | 0.0302 | 0.976 | 0.0247 |
| V-ft | 5 | 0.938 | 0.881 | 0.976 | 0.0328 | 0.976 | 0.0230 |

## Within-vehicle diagnostics (ensembles), ACC-min

| split | config_id | vehicle | n_pairs | mean_D | mean_Dhat | bias | spearman_within |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | V-roll | Audi(A6) | 32 | 1.104 | 1.095 | -0.009 | 0.940 |
| dev | V-roll | BMW(X5) | 32 | 1.216 | 1.203 | -0.013 | 0.909 |
| dev | V-roll | Mercedes(AClass) | 32 | 1.160 | 1.146 | -0.013 | 0.945 |
| dev | V-roll | Tesla(Model3) | 32 | 1.108 | 1.050 | -0.058 | 0.611 |
| test | V-roll | Audi(A6) | 15 | 1.105 | 1.104 | -0.001 | 0.125 |
| test | V-roll | BMW(X5) | 15 | 1.254 | 1.243 | -0.010 | 0.671 |
| test | V-roll | Mercedes(AClass) | 15 | 1.135 | 1.131 | -0.005 | 0.957 |
| test | V-roll | Tesla(Model3) | 15 | 1.116 | 1.024 | -0.092 | 0.643 |
| dev | V-emb | Audi(A6) | 32 | 1.104 | 1.097 | -0.007 | 0.941 |
| dev | V-emb | BMW(X5) | 32 | 1.216 | 1.190 | -0.026 | 0.919 |
| dev | V-emb | Mercedes(AClass) | 32 | 1.160 | 1.145 | -0.015 | 0.929 |
| dev | V-emb | Tesla(Model3) | 32 | 1.108 | 1.093 | -0.015 | 0.817 |
| test | V-emb | Audi(A6) | 15 | 1.105 | 1.102 | -0.003 | 0.104 |
| test | V-emb | BMW(X5) | 15 | 1.254 | 1.246 | -0.008 | 0.693 |
| test | V-emb | Mercedes(AClass) | 15 | 1.135 | 1.130 | -0.005 | 0.943 |
| test | V-emb | Tesla(Model3) | 15 | 1.116 | 1.091 | -0.025 | 0.882 |
| dev | V-ft | Audi(A6) | 32 | 1.104 | 1.095 | -0.009 | 0.942 |
| dev | V-ft | BMW(X5) | 32 | 1.216 | 1.207 | -0.009 | 0.914 |
| dev | V-ft | Mercedes(AClass) | 32 | 1.160 | 1.147 | -0.012 | 0.945 |
| dev | V-ft | Tesla(Model3) | 32 | 1.108 | 1.103 | -0.006 | 0.859 |
| test | V-ft | Audi(A6) | 15 | 1.105 | 1.103 | -0.003 | 0.125 |
| test | V-ft | BMW(X5) | 15 | 1.254 | 1.248 | -0.006 | 0.682 |
| test | V-ft | Mercedes(AClass) | 15 | 1.135 | 1.133 | -0.002 | 0.957 |
| test | V-ft | Tesla(Model3) | 15 | 1.116 | 1.098 | -0.018 | 0.864 |
| cvdev | V-ft | Audi(A6) | 32 | 1.104 | 1.080 | -0.024 | 0.789 |
| cvdev | V-ft | BMW(X5) | 32 | 1.216 | 1.172 | -0.044 | 0.866 |
| cvdev | V-ft | Mercedes(AClass) | 32 | 1.160 | 1.151 | -0.008 | 0.931 |
| cvdev | V-ft | Tesla(Model3) | 32 | 1.108 | 1.090 | -0.019 | 0.791 |
| cvdev | V-emb | Audi(A6) | 32 | 1.104 | 1.081 | -0.023 | 0.797 |
| cvdev | V-emb | BMW(X5) | 32 | 1.216 | 1.175 | -0.041 | 0.836 |
| cvdev | V-emb | Mercedes(AClass) | 32 | 1.160 | 1.150 | -0.009 | 0.939 |
| cvdev | V-emb | Tesla(Model3) | 32 | 1.108 | 1.090 | -0.019 | 0.778 |
| dev | stage1:U-roll | Audi(A6) | 32 | 1.104 | 1.096 | -0.007 | 0.892 |
| dev | stage1:U-roll | BMW(X5) | 32 | 1.216 | 1.120 | -0.095 | 0.805 |
| dev | stage1:U-roll | Mercedes(AClass) | 32 | 1.160 | 1.128 | -0.032 | 0.830 |
| dev | stage1:U-roll | Tesla(Model3) | 32 | 1.108 | 1.127 | 0.019 | 0.799 |
| test | stage1:U-roll | Audi(A6) | 15 | 1.105 | 1.089 | -0.017 | 0.175 |
| test | stage1:U-roll | BMW(X5) | 15 | 1.254 | 1.172 | -0.082 | 0.589 |
| test | stage1:U-roll | Mercedes(AClass) | 15 | 1.135 | 1.135 | -0.000 | 0.868 |
| test | stage1:U-roll | Tesla(Model3) | 15 | 1.116 | 1.116 | -0.000 | 0.886 |
| cvdev | stage4cv:U-roll | Audi(A6) | 32 | 1.104 | 1.089 | -0.014 | 0.835 |
| cvdev | stage4cv:U-roll | BMW(X5) | 32 | 1.216 | 1.116 | -0.099 | 0.791 |
| cvdev | stage4cv:U-roll | Mercedes(AClass) | 32 | 1.160 | 1.128 | -0.032 | 0.883 |
| cvdev | stage4cv:U-roll | Tesla(Model3) | 32 | 1.108 | 1.123 | 0.015 | 0.805 |

Mean within-vehicle Spearman (ensembles):

| split | config_id | controller | mean_within_vehicle_spearman |
| --- | --- | --- | --- |
| dev | V-roll | ACC-max | 1.000 |
| dev | V-roll | ACC-min | 0.851 |
| dev | V-roll | human | 1.000 |
| dev | V-roll | all cells | 0.940 |
| test | V-roll | ACC-max |  |
| test | V-roll | ACC-min | 0.599 |
| test | V-roll | human | 0.750 |
| test | V-roll | all cells | 0.675 |
| dev | V-emb | ACC-max | 1.000 |
| dev | V-emb | ACC-min | 0.902 |
| dev | V-emb | human | 1.000 |
| dev | V-emb | all cells | 0.961 |
| test | V-emb | ACC-max |  |
| test | V-emb | ACC-min | 0.655 |
| test | V-emb | human | 0.800 |
| test | V-emb | all cells | 0.728 |
| dev | V-ft | ACC-max | 1.000 |
| dev | V-ft | ACC-min | 0.915 |
| dev | V-ft | human | 1.000 |
| dev | V-ft | all cells | 0.966 |
| test | V-ft | ACC-max |  |
| test | V-ft | ACC-min | 0.657 |
| test | V-ft | human | 0.750 |
| test | V-ft | all cells | 0.704 |
| cvdev | V-ft | ACC-max | 0.000 |
| cvdev | V-ft | ACC-min | 0.844 |
| cvdev | V-ft | human | 0.750 |
| cvdev | V-ft | all cells | 0.488 |
| cvdev | V-emb | ACC-max | 0.250 |
| cvdev | V-emb | ACC-min | 0.838 |
| cvdev | V-emb | human | 1.000 |
| cvdev | V-emb | all cells | 0.635 |
| dev | stage1:U-roll | ACC-max | 0.500 |
| dev | stage1:U-roll | ACC-min | 0.831 |
| dev | stage1:U-roll | human | 1.000 |
| dev | stage1:U-roll | all cells | 0.733 |
| test | stage1:U-roll | ACC-max |  |
| test | stage1:U-roll | ACC-min | 0.629 |
| test | stage1:U-roll | human | 0.800 |
| test | stage1:U-roll | all cells | 0.715 |
| cvdev | stage4cv:U-roll | ACC-max | 0.000 |
| cvdev | stage4cv:U-roll | ACC-min | 0.829 |
| cvdev | stage4cv:U-roll | human | 1.000 |
| cvdev | stage4cv:U-roll | all cells | 0.531 |

## Paired bootstrap, pooled (model - comparator)

| model_config | seed | comparator | split | n_pairs | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V-roll | 0 | stage1:U-roll seed0 | dev | 150 | 0.121 | 0.044 | 0.209 | -0.0173 | -0.0275 | -0.0078 |
| V-roll | 0 | stage1:U-roll seed0 | test | 84 | -0.205 | -0.276 | -0.142 | +0.0194 | +0.0117 | +0.0269 |
| V-roll | 1 | stage1:U-roll seed1 | dev | 150 | 0.092 | 0.033 | 0.167 | -0.0182 | -0.0278 | -0.0092 |
| V-roll | 1 | stage1:U-roll seed1 | test | 84 | -0.075 | -0.146 | -0.017 | +0.0235 | +0.0178 | +0.0289 |
| V-roll | 2 | stage1:U-roll seed2 | dev | 150 | 0.104 | 0.042 | 0.175 | -0.0198 | -0.0287 | -0.0116 |
| V-roll | 2 | stage1:U-roll seed2 | test | 84 | -0.229 | -0.305 | -0.170 | +0.0181 | +0.0092 | +0.0273 |
| V-roll | 3 | stage1:U-roll seed3 | dev | 150 | 0.084 | 0.023 | 0.159 | -0.0162 | -0.0249 | -0.0076 |
| V-roll | 3 | stage1:U-roll seed3 | test | 84 | -0.184 | -0.280 | -0.099 | +0.0170 | +0.0111 | +0.0221 |
| V-roll | 4 | stage1:U-roll seed4 | dev | 150 | 0.088 | 0.010 | 0.182 | -0.0167 | -0.0274 | -0.0062 |
| V-roll | 4 | stage1:U-roll seed4 | test | 84 | -0.169 | -0.274 | -0.071 | +0.0188 | +0.0087 | +0.0283 |
| V-roll | ensemble | stage1:U-roll ensemble | dev | 150 | 0.090 | 0.026 | 0.167 | -0.0176 | -0.0271 | -0.0086 |
| V-roll | ensemble | stage1:U-roll ensemble | test | 84 | -0.127 | -0.191 | -0.075 | +0.0077 | +0.0019 | +0.0129 |
| V-emb | 0 | stage1:U-roll seed0 | dev | 150 | 0.149 | 0.086 | 0.221 | -0.0246 | -0.0333 | -0.0164 |
| V-emb | 0 | stage1:U-roll seed0 | test | 84 | 0.034 | 0.005 | 0.057 | -0.0116 | -0.0158 | -0.0078 |
| V-emb | 1 | stage1:U-roll seed1 | dev | 150 | 0.099 | 0.058 | 0.153 | -0.0219 | -0.0288 | -0.0154 |
| V-emb | 1 | stage1:U-roll seed1 | test | 84 | 0.015 | -0.021 | 0.050 | -0.0060 | -0.0102 | -0.0018 |
| V-emb | 2 | stage1:U-roll seed2 | dev | 150 | 0.136 | 0.082 | 0.201 | -0.0280 | -0.0363 | -0.0193 |
| V-emb | 2 | stage1:U-roll seed2 | test | 84 | 0.048 | 0.010 | 0.083 | -0.0122 | -0.0186 | -0.0056 |
| V-emb | 3 | stage1:U-roll seed3 | dev | 150 | 0.104 | 0.050 | 0.171 | -0.0222 | -0.0314 | -0.0129 |
| V-emb | 3 | stage1:U-roll seed3 | test | 84 | 0.047 | 0.019 | 0.074 | -0.0087 | -0.0123 | -0.0052 |
| V-emb | 4 | stage1:U-roll seed4 | dev | 150 | 0.129 | 0.061 | 0.212 | -0.0264 | -0.0370 | -0.0152 |
| V-emb | 4 | stage1:U-roll seed4 | test | 84 | 0.025 | -0.010 | 0.055 | -0.0093 | -0.0150 | -0.0035 |
| V-emb | ensemble | stage1:U-roll ensemble | dev | 150 | 0.117 | 0.065 | 0.180 | -0.0247 | -0.0334 | -0.0162 |
| V-emb | ensemble | stage1:U-roll ensemble | test | 84 | 0.028 | 0.004 | 0.050 | -0.0089 | -0.0127 | -0.0050 |
| V-ft | 0 | stage1:U-roll seed0 | dev | 150 | 0.153 | 0.079 | 0.239 | -0.0285 | -0.0393 | -0.0181 |
| V-ft | 0 | stage1:U-roll seed0 | test | 84 | 0.044 | 0.017 | 0.069 | -0.0145 | -0.0195 | -0.0091 |
| V-ft | 1 | stage1:U-roll seed1 | dev | 150 | 0.121 | 0.067 | 0.194 | -0.0263 | -0.0373 | -0.0155 |
| V-ft | 1 | stage1:U-roll seed1 | test | 84 | 0.028 | -0.013 | 0.064 | -0.0097 | -0.0145 | -0.0050 |
| V-ft | 2 | stage1:U-roll seed2 | dev | 150 | 0.120 | 0.065 | 0.190 | -0.0256 | -0.0351 | -0.0160 |
| V-ft | 2 | stage1:U-roll seed2 | test | 84 | 0.069 | 0.039 | 0.102 | -0.0154 | -0.0197 | -0.0111 |
| V-ft | 3 | stage1:U-roll seed3 | dev | 150 | 0.109 | 0.053 | 0.181 | -0.0254 | -0.0360 | -0.0151 |
| V-ft | 3 | stage1:U-roll seed3 | test | 84 | 0.049 | 0.019 | 0.080 | -0.0129 | -0.0176 | -0.0081 |
| V-ft | 4 | stage1:U-roll seed4 | dev | 150 | 0.127 | 0.062 | 0.209 | -0.0286 | -0.0388 | -0.0179 |
| V-ft | 4 | stage1:U-roll seed4 | test | 84 | 0.021 | -0.019 | 0.056 | -0.0126 | -0.0201 | -0.0050 |
| V-ft | ensemble | stage1:U-roll ensemble | dev | 150 | 0.122 | 0.063 | 0.197 | -0.0278 | -0.0383 | -0.0177 |
| V-ft | ensemble | stage1:U-roll ensemble | test | 84 | 0.036 | 0.013 | 0.059 | -0.0133 | -0.0177 | -0.0086 |
| V-ft | 0 | stage4 CV U-roll seed0 | cvdev | 150 | 0.082 | 0.033 | 0.146 | -0.0169 | -0.0254 | -0.0093 |
| V-ft | 1 | stage4 CV U-roll seed1 | cvdev | 150 | 0.058 | 0.021 | 0.110 | -0.0095 | -0.0174 | -0.0020 |
| V-ft | 2 | stage4 CV U-roll seed2 | cvdev | 150 | 0.122 | 0.056 | 0.204 | -0.0176 | -0.0263 | -0.0100 |
| V-ft | 3 | stage4 CV U-roll seed3 | cvdev | 150 | 0.113 | 0.051 | 0.196 | -0.0196 | -0.0288 | -0.0104 |
| V-ft | 4 | stage4 CV U-roll seed4 | cvdev | 150 | 0.142 | 0.057 | 0.235 | -0.0203 | -0.0280 | -0.0134 |
| V-ft | ensemble | stage4 CV U-roll ensemble | cvdev | 150 | 0.099 | 0.051 | 0.167 | -0.0175 | -0.0252 | -0.0105 |
| V-emb | 0 | stage4 CV U-roll seed0 | cvdev | 150 | 0.079 | 0.017 | 0.154 | -0.0170 | -0.0255 | -0.0092 |
| V-emb | 1 | stage4 CV U-roll seed1 | cvdev | 150 | 0.038 | -0.040 | 0.130 | -0.0102 | -0.0238 | +0.0018 |
| V-emb | 2 | stage4 CV U-roll seed2 | cvdev | 150 | 0.141 | 0.049 | 0.248 | -0.0212 | -0.0317 | -0.0111 |
| V-emb | 3 | stage4 CV U-roll seed3 | cvdev | 150 | 0.164 | 0.035 | 0.319 | -0.0263 | -0.0398 | -0.0133 |
| V-emb | 4 | stage4 CV U-roll seed4 | cvdev | 150 | 0.112 | 0.024 | 0.212 | -0.0174 | -0.0283 | -0.0082 |
| V-emb | ensemble | stage4 CV U-roll ensemble | cvdev | 150 | 0.139 | 0.035 | 0.261 | -0.0205 | -0.0316 | -0.0106 |
