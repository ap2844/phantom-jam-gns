# STAGE 12 SUMMARY (auto-generated; test reported, never used for decisions; rules in DL/STAGE12_PLAN.md)

Steps ok: 6; FAILED: none

## E2 synthetic known-answer noise experiment (law f_dv=.6, f_v=-.3; margin m = +.12 stable / -.005 near-boundary / -.04 unstable)
Predictions (linear LS | MLP): P1 corrected flips unstable->stable & shifts margin up: FAILS | FAILS;  P2 sham ~ plain: HOLDS | HOLDS;  P3 analytic identity: HOLDS (max err 1.5e-13);  P4 stable regime stays stable: HOLDS | HOLDS
Mean margin shift vs plain at eta=5% (linear): stable: corr +3.458, sham -0.0003; near: corr +5.783, sham -0.0003; unstable: corr +0.928, sham +0.0010
linear LS (20 datasets/seeds per cell; wrong-sign = false-stable if truly unstable, false-unstable if truly stable; amp = 4-follower dip ratio, truth in last col):
| regime | eta | arm | m-hat mean (true) | wrong-sign | f_s / f_dv / f_v | amp-hat med / true |
|---|---|---|---|---|---|---|
| stable | 0 | clean | +0.120 (+0.120) | 0.00 | 0.105/0.600/-0.300 | 0.38 / 0.38 |
| stable | 0.01 | plain | +0.115 (+0.120) | 0.00 | 0.102/0.597/-0.292 | 0.38 / 0.38 |
| stable | 0.01 | corrected | +0.181 (+0.120) | 0.00 | 0.135/0.633/-0.383 | 0.36 / 0.38 |
| stable | 0.05 | plain | +0.039 (+0.120) | 0.00 | 0.048/0.537/-0.142 | 0.42 / 0.38 |
| stable | 0.05 | corrected | +3.497 (+0.120) | 0.00 | 0.682/1.242/-1.897 | 0.30 / 0.38 |
| stable | 0.05 | sham | +0.038 (+0.120) | 0.00 | 0.048/0.535/-0.142 | 0.42 / 0.38 |
| stable | 0.05 | partial | +1.066 (+0.120) | 0.00 | 0.365/0.889/-1.020 | 0.31 / 0.38 |
| near | 0 | clean | -0.005 (-0.005) | 0.00 | 0.230/0.600/-0.300 | 0.70 / 0.70 |
| near | 0.01 | plain | -0.007 (-0.005) | 0.00 | 0.212/0.604/-0.276 | 0.69 / 0.70 |
| near | 0.01 | corrected | +0.041 (-0.005) | 1.00 | 0.413/0.561/-0.545 | 0.71 / 0.70 |
| near | 0.05 | plain | +0.007 (-0.005) | 0.85 | -0.063/0.662/0.091 | nan / 0.70 |
| near | 0.05 | corrected | +5.790 (-0.005) | 1.00 | 3.191/-0.026/-4.258 | 0.71 / 0.70 |
| near | 0.05 | sham | +0.006 (-0.005) | 0.90 | -0.061/0.661/0.088 | nan / 0.70 |
| near | 0.05 | partial | +1.274 (-0.005) | 1.00 | 1.564/0.318/-2.083 | 0.72 / 0.70 |
| unstable | 0 | clean | -0.040 (-0.040) | 0.00 | 0.265/0.600/-0.300 | 0.78 / 0.78 |
| unstable | 0.01 | plain | -0.040 (-0.040) | 0.00 | 0.259/0.601/-0.293 | 0.78 / 0.78 |
| unstable | 0.01 | corrected | -0.037 (-0.040) | 0.00 | 0.327/0.589/-0.374 | 0.79 / 0.78 |
| unstable | 0.05 | plain | -0.033 (-0.040) | 0.00 | 0.132/0.622/-0.143 | 0.74 / 0.78 |
| unstable | 0.05 | corrected | +0.894 (-0.040) | 1.00 | 1.606/0.374/-1.891 | 0.77 / 0.78 |
| unstable | 0.05 | sham | -0.032 (-0.040) | 0.00 | 0.127/0.624/-0.137 | 0.74 / 0.78 |
| unstable | 0.05 | partial | +0.155 (-0.040) | 1.00 | 0.869/0.498/-1.017 | 0.79 / 0.78 |
tanh MLP 3-32-32-1 (5 datasets/seeds per cell; wrong-sign = false-stable if truly unstable, false-unstable if truly stable; amp = 4-follower dip ratio, truth in last col):
| regime | eta | arm | m-hat mean (true) | wrong-sign | f_s / f_dv / f_v | amp-hat med / true |
|---|---|---|---|---|---|---|
| stable | 0 | clean | +0.120 (+0.120) | 0.00 | 0.106/0.596/-0.302 | 0.38 / 0.38 |
| stable | 0.01 | plain | +0.113 (+0.120) | 0.00 | 0.102/0.594/-0.291 | 0.38 / 0.38 |
| stable | 0.01 | corrected | +0.188 (+0.120) | 0.00 | 0.138/0.634/-0.392 | 0.36 / 0.38 |
| stable | 0.05 | plain | +0.037 (+0.120) | 0.00 | 0.048/0.528/-0.141 | 0.42 / 0.38 |
| stable | 0.05 | corrected | +3.507 (+0.120) | 0.00 | 0.671/1.280/-1.870 | 0.29 / 0.38 |
| stable | 0.05 | sham | +0.032 (+0.120) | 0.00 | 0.046/0.504/-0.135 | 0.43 / 0.38 |
| stable | 0.05 | partial | +1.063 (+0.120) | 0.00 | 0.359/0.902/-1.008 | 0.31 / 0.38 |
| near | 0 | clean | -0.006 (-0.005) | 0.00 | 0.232/0.595/-0.303 | 0.70 / 0.70 |
| near | 0.01 | plain | -0.008 (-0.005) | 0.00 | 0.213/0.601/-0.278 | 0.69 / 0.70 |
| near | 0.01 | corrected | +0.042 (-0.005) | 1.00 | 0.432/0.547/-0.569 | 0.72 / 0.70 |
| near | 0.05 | plain | +nan (-0.005) | 0.00 | nan/nan/nan | nan / 0.70 |
| near | 0.05 | corrected | +5.541 (-0.005) | 1.00 | 3.176/-0.074/-4.237 | 0.71 / 0.70 |
| near | 0.05 | sham | +nan (-0.005) | 0.00 | nan/nan/nan | nan / 0.70 |
| near | 0.05 | partial | +1.196 (-0.005) | 1.00 | 1.554/0.289/-2.070 | 0.72 / 0.70 |
| unstable | 0 | clean | -0.041 (-0.040) | 0.00 | 0.266/0.596/-0.301 | 0.78 / 0.78 |
| unstable | 0.01 | plain | -0.041 (-0.040) | 0.00 | 0.261/0.598/-0.295 | 0.78 / 0.78 |
| unstable | 0.01 | corrected | -0.041 (-0.040) | 0.00 | 0.333/0.575/-0.381 | 0.80 / 0.78 |
| unstable | 0.05 | plain | -0.034 (-0.040) | 0.00 | 0.135/0.624/-0.145 | 0.73 / 0.78 |
| unstable | 0.05 | corrected | +0.727 (-0.040) | 1.00 | 1.538/0.347/-1.804 | 0.78 / 0.78 |
| unstable | 0.05 | sham | -0.031 (-0.040) | 0.00 | 0.107/0.609/-0.113 | 0.72 / 0.78 |
| unstable | 0.05 | partial | +0.122 (-0.040) | 1.00 | 0.847/0.485/-0.987 | 0.80 / 0.78 |

## E3 noise audit, MONOTONE arch (stage-10 I5 protocol: eta=5% SD v, 100 fixed epochs; arms x checkpoint; mean over seeds x types)
| arm | ckpt | seeds | stable share | false-stable | coll (seed-sum) | test rho ens | f_s | f_dv | f_v | margin | D2 disagree (margin vs D-hat) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N-clean | sel | 5 | 0.034 | .000 | 0 | .854 | 0.026 | 0.148 | -0.020 | -0.0227 | .060 |
| N-clean | final | 5 | 0.017 | .000 | 0 | .849 | 0.025 | 0.159 | -0.016 | -0.0222 | .061 |
| N-plain | sel | 5 | 0.042 | .008 | 0 | .856 | 0.026 | 0.130 | -0.019 | -0.0227 | .096 |
| N-plain | final | 5 | 0.026 | .009 | 0 | .859 | 0.025 | 0.139 | -0.016 | -0.0225 | .072 |
| N-corr | sel | 5 | 0.564 | .564 | 155 | .658 | 0.050 | 0.606 | -0.058 | -0.0094 | .397 |
| N-corr | final | 5 | 0.748 | .748 | 0 | .396 | 0.113 | 3.460 | -0.077 | 0.1637 | .263 |
| N-sham | sel | 5 | 0.034 | .008 | 0 | .854 | 0.029 | 0.148 | -0.025 | -0.0243 | .084 |
| N-sham | final | 5 | 0.025 | .017 | 0 | .853 | 0.028 | 0.131 | -0.024 | -0.0246 | .090 |
| N-part50 | sel | 5 | 0.617 | .617 | 37 | .529 | 0.045 | 0.758 | -0.039 | 0.0015 | .609 |
| N-part50 | final | 5 | 0.330 | .320 | 0 | .322 | 0.043 | 0.804 | -0.027 | -0.0062 | .399 |
D1 [sel]: corrected-sham, healthy cells 0/15: mean d f_s=+nan, d f_v=+nan (predicted +,-), both-signs 0/0 -> INCONCLUSIVE (<3 healthy cells)
D1 [final]: corrected-sham, healthy cells 15/15: mean d f_s=+0.0797, d f_v=-0.0491 (predicted +,-), both-signs 15/15 -> SUPPORTED
D3 [sel]: partial a=.5 collisions<=clean+2 on all seeds: False; false-stable proxy (stable share) <= plain+.1: False (0.592 vs 0.042); Spearman-in-clean-spread: see test rho column
D3 [final]: partial a=.5 collisions<=clean+2 on all seeds: True; false-stable proxy (stable share) <= plain+.1: False (0.275 vs 0.025); Spearman-in-clean-spread: see test rho column
Comparison with stage-10 I5 (unconstrained U-roll arch): stable share / mean f_v / mean margin, unconstrained -> monotone (sel checkpoint)
| arm | stable share | f_v | margin |
|---|---|---|---|
| N-clean | 0.017 -> 0.034 | -0.032 -> -0.020 | -0.0610 -> -0.0227 |
| N-plain | 0.017 -> 0.042 | -0.041 -> -0.019 | -0.0748 -> -0.0227 |
| N-corr | 0.577 -> 0.564 | +0.039 -> -0.058 | -0.5552 -> -0.0094 |
| N-sham | 0.035 -> 0.034 | -0.016 -> -0.025 | -0.0308 -> -0.0243 |
| N-part50 | 0.050 -> 0.617 | +0.027 -> -0.039 | -0.2212 -> +0.0015 |

## E1 causal-target check (one-sided SG, same span/order; labels, splits, folds, replay inputs frozen)
causal vs centred target: mean |diff| 0.0241, corr 0.9963; centred self-check max diff 1.1e-13; rows in expanding window 400
| model (seeds/cv seeds) | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll (dev+test, seed-sum) |
|---|---|---|---|---|---|
| causal U-roll (5/5) | .835/.782/.798/.881 | .730/.758/.780/.056 | .892/.903/.809/.857 | .053/.065/.041 | 2 |
| causal V-ft (5/5) | .954/.903/.947/.972 | .836/.515/.899/.147 | .923/.924/.862/.929 | .026/.046/.028 | 2 |
| centred U-roll (5/5) | .831/.782/.800/.741 | .735/.758/.782/.042 | .893/.903/.810/.857 | .053/.063/.040 | 3 |
| centred V-ft (5/5) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 |
Paired differences (Spearman diff, 95% event bootstrap CI; decisive = first row, CV-dev column):
| comparison | dev | CV-dev | test | MAE diff CV-dev |
|---|---|---|---|---|
| causal V-ft - causal U-roll | +0.119[+0.062,+0.195] | +0.107[+0.051,+0.177] | +0.031[+0.007,+0.053] | -0.0192 |
| centred V-ft - centred U-roll | +0.122[+0.063,+0.197] | +0.099[+0.051,+0.167] | +0.036[+0.013,+0.059] | -0.0175 |
| causal V-ft - centred V-ft | +0.001[-0.004,+0.007] | +0.002[-0.005,+0.009] | -0.006[-0.016,-0.001] | -0.0002 |
| causal U-roll - centred U-roll | +0.004[-0.002,+0.012] | -0.006[-0.023,+0.006] | -0.002[-0.006,+0.004] | +0.0015 |
causal V-ft - verified cf (test, reported only): +0.044[+0.015,+0.064], MAE diff -0.0204; centred V-ft - cf: +0.050[+0.022,+0.072]
E1 VERDICT: V-ft lead SURVIVES the causal filter (CV-dev pooled paired CI lo = +0.051; rule: lo > 0)
