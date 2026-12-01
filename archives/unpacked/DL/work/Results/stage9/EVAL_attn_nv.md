# Stage 9 attn_nv evaluation


Decision (dev, vs V-ft numpy ensemble):

```
{
 "T-attn30-novehicle": {
  "dev_ens": 0.8647726565625139,
  "vft_dev_ens": 0.9530752477887907,
  "diff": -0.08830259122627682,
  "ci_lo": -0.16755831803836746,
  "ci_hi": -0.027488749439034503,
  "advance": false
 }
}
```

## dev overall

| config_id | seed | spearman | mae |
| --- | --- | --- | --- |
| T-attn30-novehicle | 0 | 0.846 | 0.0485 |
| T-attn30-novehicle | 1 | 0.857 | 0.0459 |
| T-attn30-novehicle | 2 | 0.842 | 0.0482 |
| T-attn30-novehicle | 3 | 0.854 | 0.0480 |
| T-attn30-novehicle | 4 | 0.856 | 0.0489 |
| T-attn30-novehicle | ensemble | 0.865 | 0.0454 |
| U-roll | 0 | 0.795 | 0.0555 |
| U-roll | 1 | 0.833 | 0.0531 |
| U-roll | 2 | 0.814 | 0.0553 |
| U-roll | 3 | 0.836 | 0.0520 |
| U-roll | 4 | 0.819 | 0.0542 |
| U-roll | ensemble | 0.831 | 0.0529 |
| V-ft | 0 | 0.948 | 0.0270 |
| V-ft | 1 | 0.954 | 0.0268 |
| V-ft | 2 | 0.934 | 0.0297 |
| V-ft | 3 | 0.945 | 0.0266 |
| V-ft | 4 | 0.947 | 0.0256 |
| V-ft | ensemble | 0.953 | 0.0251 |

## test overall

| config_id | seed | spearman | mae |
| --- | --- | --- | --- |
| T-attn30-novehicle | 0 | 0.875 | 0.1325 |
| T-attn30-novehicle | 1 | 0.434 | 0.0780 |
| T-attn30-novehicle | 2 | 0.804 | 0.0515 |
| T-attn30-novehicle | 3 | 0.854 | 0.0529 |
| T-attn30-novehicle | 4 | 0.863 | 0.1165 |
| T-attn30-novehicle | ensemble | 0.875 | 0.0585 |
| U-roll | 0 | 0.884 | 0.0417 |
| U-roll | 1 | 0.874 | 0.0413 |
| U-roll | 2 | 0.863 | 0.0450 |
| U-roll | 3 | 0.875 | 0.0408 |
| U-roll | 4 | 0.892 | 0.0417 |
| U-roll | ensemble | 0.893 | 0.0398 |
| V-ft | 0 | 0.928 | 0.0272 |
| V-ft | 1 | 0.901 | 0.0316 |
| V-ft | 2 | 0.932 | 0.0296 |
| V-ft | 3 | 0.923 | 0.0279 |
| V-ft | 4 | 0.913 | 0.0291 |
| V-ft | ensemble | 0.929 | 0.0266 |

## Paired (overall)

| model_config | comparator | split | spearman_model | spearman_comp | spearman_diff | spearman_diff_lo | spearman_diff_hi | mae_diff | mae_diff_lo | mae_diff_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T-attn30-novehicle | V-ft (numpy) ensemble | dev | 0.865 | 0.953 | -0.088 | -0.168 | -0.027 | 0.0204 | 0.0101 | 0.0305 |
| T-attn30-novehicle | U-roll (numpy) ensemble | dev | 0.865 | 0.831 | 0.034 | 0.009 | 0.057 | -0.0074 | -0.0108 | -0.0040 |
| T-attn30-novehicle | V-ft (numpy) ensemble | test | 0.875 | 0.929 | -0.054 | -0.113 | -0.001 | 0.0320 | 0.0167 | 0.0464 |
| T-attn30-novehicle | U-roll (numpy) ensemble | test | 0.875 | 0.893 | -0.018 | -0.071 | 0.029 | 0.0187 | 0.0029 | 0.0351 |
| T-attn30-novehicle | cf_stability_mlp (supplied) | test | 0.875 | 0.879 | -0.004 | -0.052 | 0.033 | 0.0102 | -0.0047 | 0.0263 |
