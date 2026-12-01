# Stage 9 attn_v evaluation


Decision (dev, vs V-ft numpy ensemble):

```
{
 "T-attn30": {
  "dev_ens": 0.9553971287612782,
  "vft_dev_ens": 0.9530752477887907,
  "diff": 0.0023218809724875333,
  "ci_lo": -0.023141609595348552,
  "ci_hi": 0.024709830246767997,
  "advance": false
 }
}
```

## dev overall

| config_id | seed | spearman | mae |
| --- | --- | --- | --- |
| T-attn30 | 0 | 0.950 | 0.0258 |
| T-attn30 | 1 | 0.945 | 0.0305 |
| T-attn30 | 2 | 0.959 | 0.0233 |
| T-attn30 | 3 | 0.934 | 0.0291 |
| T-attn30 | 4 | 0.942 | 0.0292 |
| T-attn30 | ensemble | 0.955 | 0.0246 |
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
| T-attn30 | 0 | 0.457 | 0.0923 |
| T-attn30 | 1 | 0.479 | 0.0987 |
| T-attn30 | 2 | 0.926 | 0.0311 |
| T-attn30 | 3 | 0.762 | 0.0456 |
| T-attn30 | 4 | 0.832 | 0.0492 |
| T-attn30 | ensemble | 0.520 | 0.0588 |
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
| T-attn30 | V-ft (numpy) ensemble | dev | 0.955 | 0.953 | 0.002 | -0.023 | 0.025 | -0.0005 | -0.0046 | 0.0040 |
| T-attn30 | U-roll (numpy) ensemble | dev | 0.955 | 0.831 | 0.125 | 0.074 | 0.192 | -0.0283 | -0.0375 | -0.0196 |
| T-attn30 | V-ft (numpy) ensemble | test | 0.520 | 0.929 | -0.409 | -0.441 | -0.363 | 0.0322 | 0.0265 | 0.0374 |
| T-attn30 | U-roll (numpy) ensemble | test | 0.520 | 0.893 | -0.373 | -0.412 | -0.326 | 0.0190 | 0.0126 | 0.0259 |
| T-attn30 | cf_stability_mlp (supplied) | test | 0.520 | 0.879 | -0.359 | -0.396 | -0.314 | 0.0104 | 0.0023 | 0.0193 |
