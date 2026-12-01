# STAGE 11 REPORT: same-information benchmark tracks

AstaZero only; frozen events_v4 / splits; canonical stage-0 numpy replay + scoring; 5 seeds (IDM: one deterministic fit); strict paired event bootstrap (n_boot=1000). Plan: STAGE11_PLAN.md (pre-declared 2026-12-01). Test is reported, never used to decide. Dev ens = seed-mean ensemble on the 150 dev pairs (in-sample for the acceleration objective); CV-dev = leave-one-run-out ensemble (stage-4 folds); collisions = non-positive-gap replays summed over seeds (dev+test; CV column: CV-dev over seeds). gap / speed RMSE = mean over scored pairs of the replay trajectory RMSE vs the recording (seed-mean for ensembles). E2 = mean within-(type x vehicle) Spearman. `*` none.

## Verdicts (mechanical, pre-declared rules)

- **Track B**: NO SOTA CLAIM; TIE: "vehicle conditioning is what matters" (V-ft - cf-V-ft CI contains 0 on ['cv', 'test'])
- **Track A**: NO SOTA CLAIM (CI lo > 0 on CV-dev and test not met against every comparator)

  - Track B detail: `{"V-ft-cfVft_CV_lo>0": false, "V-ft-IDMveh_CV_lo>0": true, "V-ft-cfVft_dev>=0": true, "V-ft-IDMveh_dev>=0": true, "V-ft-cfVft_CI_contains_0": {"dev": false, "cv": true, "test": true}}`
  - Track A detail (CI lo of U-roll - comparator): `{"cf-stability (supplied, test only)": {"test_lo": -0.006491988802599267, "cv_lo": null, "claim": false}, "cf-MLP-jac": {"test_lo": -0.010096469692356195, "cv_lo": -0.2324476378902753, "claim": false}, "IDM-type": {"test_lo": 0.05863659831455695, "cv_lo": -0.15404327098900192, "claim": false}}`

Rules: Track B claim 'V-ft SOTA (vehicle-aware)' iff V-ft - cf-V-ft AND V-ft - IDM-veh both have CV-dev pooled diff CI lo > 0 and dev-ens diff >= 0; if V-ft - cf-V-ft CI contains 0 (read as: on CV-dev or on test) -> tie, 'vehicle conditioning is what matters'. Track A: no SOTA claim unless CI lo > 0 on CV-dev and test (cf-stability has test predictions only, so its criterion is test lo > 0).

## Track A (controller-type information only)

### Dev ensemble (150 pairs)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cf-stability | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cf-MLP-jac | .830 | .721 | .813 | .706 | .056 / .054 / .051 | .054 | 29 | 0 | 2.350 | .391 | .786 |
| U-roll | .831 | .782 | .800 | .741 | .045 / .054 / .044 | .053 | 3 | 0 | 2.383 | .392 | .733 |
| IDM-type | .684 | .515 | .638 | .336 | .089 / .121 / .091 | .116 | 0 | 0 | 3.272 | .508 | .776 |

### CV-dev (leave-one-run-out ensemble)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cf-stability | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cf-MLP-jac | .828 | .818 | .796 | .881 | .049 / .058 / .053 | .057 | 3 | 0 | 2.896 | .447 | .931 |
| U-roll | .735 | .758 | .782 | .042 | .049 / .059 / .121 | .063 | 7 | 0 | 3.151 | .460 | .531 |
| IDM-type | .720 | .491 | .684 | .531 | .085 / .120 / .091 | .116 | 0 | 0 | 3.534 | .520 | .738 |

### Test (84 pairs)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cf-stability | .879 | .941 | .823 | .714 | .031 / .050 / .067 | .048 | n/a | 0 | 10.659 | .568 | .807 |
| cf-MLP-jac | .863 | .879 | .819 | .476 | .037 / .042 / .077 | .044 | 29 | 0 | 5.333 | .497 | .766 |
| U-roll | .893 | .903 | .810 | .857 | .029 / .041 / .050 | .040 | 3 | 0 | 3.410 | .465 | .715 |
| IDM-type | .772 | .738 | .640 | .095 | .076 / .123 / .110 | .113 | 0 | 0 | 4.819 | .543 | .571 |

## Track B (vehicle-aware)

### Dev ensemble (150 pairs)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V-ft | .953 | .879 | .947 | .986 | .040 / .025 / .015 | .025 | 2 | 0 | 1.635 | .273 | .966 |
| cf-V-ft | .943 | .842 | .945 | .916 | .054 / .024 / .028 | .027 | 30 | 0 | 1.801 | .292 | .917 |
| IDM-veh | .683 | .576 | .650 | .797 | .059 / .129 / .057 | .119 | 0 | 0 | 2.789 | .497 | .770 |

### CV-dev (leave-one-run-out ensemble)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V-ft | .834 | .515 | .894 | .105 | .052 / .040 / .099 | .046 | 7 | 0 | 2.690 | .382 | .488 |
| cf-V-ft | .890 | .806 | .898 | .783 | .049 / .041 / .055 | .043 | 6 | 0 | 2.582 | .385 | .840 |
| IDM-veh | .703 | .588 | .666 | .804 | .055 / .126 / .058 | .116 | 0 | 0 | 2.955 | .503 | .725 |

### Test (84 pairs)

| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | gap RMSE (m) | speed RMSE (m/s) | E2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V-ft | .929 | .924 | .871 | .976 | .026 / .027 / .023 | .027 | 2 | 0 | 2.767 | .391 | .704 |
| cf-V-ft | .928 | .900 | .881 | .929 | .037 / .026 / .033 | .029 | 30 | 0 | 4.722 | .425 | .785 |
| IDM-veh | .815 | .835 | .703 | .952 | .063 / .131 / .062 | .111 | 0 | 0 | 4.108 | .517 | .594 |

## Paired differences (a - b; 95% CI; pooled + per controller)

### B1: V-ft - cf-V-ft  (Track B)

- dev ens: rho +0.011 [+0.001,+0.022], MAE -0.0016 [-0.0031,+0.0001] (n=150 pairs); per controller: human +0.036 [-0.360,+0.360]; ACC-min +0.002 [-0.010,+0.012]; ACC-max +0.070 [-0.200,+1.000]
- CV-dev: rho -0.055 [-0.151,+0.013], MAE +0.0030 [-0.0030,+0.0112] (n=150 pairs); per controller: human -0.291 [-0.559,+0.199]; ACC-min -0.005 [-0.017,+0.008]; ACC-max -0.678 [-1.213,+1.000]
- test: rho +0.001 [-0.017,+0.016], MAE -0.0026 [-0.0049,-0.0004] (n=84 pairs); per controller: human +0.024 [-0.024,+0.167]; ACC-min -0.010 [-0.044,+0.009]; ACC-max +0.048 [+0.000,+0.200]

### B2: V-ft - IDM-veh  (Track B)

- dev ens: rho +0.270 [+0.193,+0.347], MAE -0.0935 [-0.1115,-0.0749] (n=150 pairs); per controller: human +0.303 [+0.224,+0.559]; ACC-min +0.297 [+0.209,+0.403]; ACC-max +0.189 [+0.000,+0.800]
- CV-dev: rho +0.132 [+0.006,+0.253], MAE -0.0696 [-0.0859,-0.0518] (n=150 pairs); per controller: human -0.073 [-0.248,+0.062]; ACC-min +0.228 [+0.142,+0.329]; ACC-max -0.699 [-1.035,+0.800]
- test: rho +0.114 [+0.064,+0.178], MAE -0.0847 [-0.0966,-0.0733] (n=84 pairs); per controller: human +0.088 [+0.000,+0.262]; ACC-min +0.168 [+0.079,+0.269]; ACC-max +0.024 [+0.024,+0.200]

### A1: U-roll - cf-stability  (Track A)

- test: rho +0.014 [-0.006,+0.029], MAE -0.0085 [-0.0125,-0.0047] (n=84 pairs); per controller: human -0.038 [-0.081,+0.033]; ACC-min -0.012 [-0.041,+0.012]; ACC-max +0.143 [+0.000,+0.200]

### A2: U-roll - cf-MLP-jac  (Track A)

- dev ens: rho +0.000 [-0.018,+0.021], MAE -0.0008 [-0.0024,+0.0009] (n=150 pairs); per controller: human +0.061 [-0.062,+0.348]; ACC-min -0.014 [-0.032,+0.001]; ACC-max +0.035 [-0.028,+0.400]
- CV-dev: rho -0.092 [-0.232,+0.005], MAE +0.0063 [-0.0007,+0.0166] (n=150 pairs); per controller: human -0.061 [-0.087,+0.000]; ACC-min -0.014 [-0.039,+0.004]; ACC-max -0.839 [-1.326,+0.050]
- test: rho +0.030 [-0.010,+0.068], MAE -0.0046 [-0.0078,-0.0013] (n=84 pairs); per controller: human +0.024 [-0.018,+0.119]; ACC-min -0.009 [-0.028,+0.011]; ACC-max +0.381 [+0.200,+0.600]

### A3: U-roll - IDM-type  (Track A)

- dev ens: rho +0.147 [+0.102,+0.205], MAE -0.0634 [-0.0735,-0.0531] (n=150 pairs); per controller: human +0.267 [+0.000,+0.373]; ACC-min +0.161 [+0.107,+0.222]; ACC-max +0.406 [+0.000,+1.200]
- CV-dev: rho +0.015 [-0.154,+0.139], MAE -0.0523 [-0.0654,-0.0381] (n=150 pairs); per controller: human +0.267 [-0.199,+0.373]; ACC-min +0.098 [+0.050,+0.145]; ACC-max -0.490 [-1.234,+1.400]
- test: rho +0.122 [+0.059,+0.206], MAE -0.0728 [-0.0817,-0.0632] (n=84 pairs); per controller: human +0.165 [-0.018,+0.404]; ACC-min +0.171 [+0.069,+0.288]; ACC-max +0.762 [+0.200,+1.200]

### E1: cf-V-ft - cf-MLP-jac  (vehicle-conditioning effect)

- dev ens: rho +0.112 [+0.061,+0.176], MAE -0.0271 [-0.0359,-0.0178] (n=150 pairs); per controller: human +0.121 [+0.087,+0.398]; ACC-min +0.132 [+0.070,+0.232]; ACC-max +0.210 [-0.600,+0.489]
- CV-dev: rho +0.062 [+0.013,+0.122], MAE -0.0141 [-0.0213,-0.0076] (n=150 pairs); per controller: human -0.012 [-0.199,+0.099]; ACC-min +0.102 [+0.046,+0.189]; ACC-max -0.098 [-0.600,+0.200]
- test: rho +0.064 [+0.019,+0.110], MAE -0.0152 [-0.0200,-0.0101] (n=84 pairs); per controller: human +0.021 [+0.000,+0.071]; ACC-min +0.062 [+0.020,+0.110]; ACC-max +0.452 [+0.400,+0.452]

### E2: IDM-veh - IDM-type  (vehicle-conditioning effect)

- dev ens: rho -0.000 [-0.044,+0.041], MAE +0.0023 [+0.0011,+0.0033] (n=150 pairs); per controller: human +0.061 [-0.149,+0.061]; ACC-min +0.011 [-0.025,+0.057]; ACC-max +0.462 [-0.400,+0.800]
- CV-dev: rho -0.018 [-0.068,+0.026], MAE -0.0002 [-0.0018,+0.0015] (n=150 pairs); per controller: human +0.097 [-0.062,+0.097]; ACC-min -0.018 [-0.064,+0.033]; ACC-max +0.273 [-0.400,+1.200]
- test: rho +0.043 [+0.011,+0.077], MAE -0.0014 [-0.0030,+0.0002] (n=84 pairs); per controller: human +0.097 [-0.099,+0.325]; ACC-min +0.063 [+0.024,+0.109]; ACC-max +0.857 [+0.200,+1.000]

## Notes / deviations

- U-roll: seeds full=5 cv=5
- V-ft: seeds full=5 cv=5
- cf-MLP-jac: seeds full=5 cv=5
- cf-V-ft: seeds full=5 cv=5
- IDM-type: seeds full=1 cv=1
- IDM-veh: seeds full=1 cv=1
- cf-stability: seeds full=0 cv=0
