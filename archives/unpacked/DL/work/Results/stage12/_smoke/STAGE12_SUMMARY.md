# STAGE 12 SUMMARY (auto-generated; test reported, never used for decisions; rules in DL/STAGE12_PLAN.md)

Steps ok: 6; FAILED: none  [SMOKE RUN: tiny settings, numbers meaningless]

## E2 synthetic known-answer noise experiment (law f_dv=.6, f_v=-.3; margin m = +.12 stable / -.005 near-boundary / -.04 unstable)
Predictions (linear LS | MLP): P1 corrected flips unstable->stable & shifts margin up: HOLDS | FAILS;  P2 sham ~ plain: FAILS | HOLDS;  P3 analytic identity: HOLDS (max err 2.6e-13);  P4 stable regime stays stable: HOLDS | HOLDS
Mean margin shift vs plain at eta=5% (linear): stable: corr +2.186, sham -0.0099; near: corr +5.791, sham +0.0208; unstable: corr +1.051, sham -0.0037
linear LS (3 datasets/seeds per cell; wrong-sign = false-stable if truly unstable, false-unstable if truly stable; amp = 4-follower dip ratio, truth in last col):
| regime | eta | arm | m-hat mean (true) | wrong-sign | f_s / f_dv / f_v | amp-hat med / true |
|---|---|---|---|---|---|---|
| stable | 0 | clean | +0.121 (+0.120) | 0.00 | 0.106/0.601/-0.301 | 0.38 / 0.38 |
| stable | 0.01 | plain | +0.117 (+0.120) | 0.00 | 0.103/0.598/-0.295 | 0.38 / 0.38 |
| stable | 0.01 | corrected | +0.164 (+0.120) | 0.00 | 0.130/0.623/-0.365 | 0.37 / 0.38 |
| stable | 0.05 | plain | +0.056 (+0.120) | 0.00 | 0.062/0.553/-0.182 | 0.40 / 0.38 |
| stable | 0.05 | corrected | +2.242 (+0.120) | 0.00 | 0.550/1.088/-1.509 | 0.30 / 0.38 |
| stable | 0.05 | sham | +0.046 (+0.120) | 0.00 | 0.052/0.537/-0.158 | 0.41 / 0.38 |
| stable | 0.05 | partial | +0.748 (+0.120) | 0.00 | 0.306/0.820/-0.846 | 0.32 / 0.38 |
| near | 0 | clean | -0.005 (-0.005) | 0.00 | 0.233/0.599/-0.304 | 0.70 / 0.70 |
| near | 0.01 | plain | -0.007 (-0.005) | 0.00 | 0.215/0.603/-0.280 | 0.70 / 0.70 |
| near | 0.01 | corrected | +0.048 (-0.005) | 1.00 | 0.424/0.557/-0.559 | 0.71 / 0.70 |
| near | 0.05 | plain | +0.008 (-0.005) | 0.33 | -0.066/0.674/0.097 | 0.66 / 0.70 |
| near | 0.05 | corrected | +5.799 (-0.005) | 1.00 | 3.244/-0.157/-4.338 | 0.72 / 0.70 |
| near | 0.05 | sham | +0.029 (-0.005) | 0.67 | -0.134/0.689/0.186 | nan / 0.70 |
| near | 0.05 | partial | +1.272 (-0.005) | 1.00 | 1.589/0.258/-2.120 | 0.73 / 0.70 |
| unstable | 0 | clean | -0.040 (-0.040) | 0.00 | 0.266/0.599/-0.302 | 0.78 / 0.78 |
| unstable | 0.01 | plain | -0.040 (-0.040) | 0.00 | 0.259/0.601/-0.292 | 0.78 / 0.78 |
| unstable | 0.01 | corrected | -0.037 (-0.040) | 0.00 | 0.346/0.584/-0.394 | 0.79 / 0.78 |
| unstable | 0.05 | plain | -0.033 (-0.040) | 0.00 | 0.130/0.621/-0.140 | 0.74 / 0.78 |
| unstable | 0.05 | corrected | +1.018 (-0.040) | 1.00 | 1.653/0.378/-1.944 | 0.77 / 0.78 |
| unstable | 0.05 | sham | -0.036 (-0.040) | 0.00 | 0.174/0.603/-0.191 | 0.78 / 0.78 |
| unstable | 0.05 | partial | +0.181 (-0.040) | 1.00 | 0.891/0.500/-1.042 | 0.79 / 0.78 |
tanh MLP 3-32-32-1 (2 datasets/seeds per cell; wrong-sign = false-stable if truly unstable, false-unstable if truly stable; amp = 4-follower dip ratio, truth in last col):
| regime | eta | arm | m-hat mean (true) | wrong-sign | f_s / f_dv / f_v | amp-hat med / true |
|---|---|---|---|---|---|---|
| stable | 0 | clean | +0.149 (+0.120) | 0.00 | 0.114/0.648/-0.324 | 0.38 / 0.38 |
| stable | 0.01 | plain | +0.144 (+0.120) | 0.00 | 0.111/0.646/-0.317 | 0.38 / 0.38 |
| stable | 0.01 | corrected | +0.205 (+0.120) | 0.00 | 0.140/0.673/-0.395 | 0.37 / 0.38 |
| stable | 0.05 | plain | +0.061 (+0.120) | 0.00 | 0.064/0.590/-0.184 | 0.42 / 0.38 |
| stable | 0.05 | corrected | +3.142 (+0.120) | 0.00 | 0.633/1.273/-1.752 | 0.29 / 0.38 |
| stable | 0.05 | sham | +0.018 (+0.120) | 0.00 | 0.033/0.592/-0.081 | 0.54 / 0.38 |
| stable | 0.05 | partial | +0.988 (+0.120) | 0.00 | 0.345/0.915/-0.956 | 0.31 / 0.38 |
| near | 0 | clean | -0.009 (-0.005) | 0.00 | 0.076/0.698/-0.091 | 0.66 / 0.70 |
| near | 0.01 | plain | -0.009 (-0.005) | 0.00 | 0.068/0.699/-0.080 | 0.66 / 0.70 |
| near | 0.01 | corrected | +0.001 (-0.005) | 0.50 | 0.125/0.708/-0.158 | 0.67 / 0.70 |
| near | 0.05 | plain | +nan (-0.005) | 0.00 | nan/nan/nan | nan / 0.70 |
| near | 0.05 | corrected | +6.926 (-0.005) | 1.00 | 3.651/-0.343/-4.860 | 0.75 / 0.70 |
| near | 0.05 | sham | +nan (-0.005) | 0.00 | nan/nan/nan | nan / 0.70 |
| near | 0.05 | partial | +1.457 (-0.005) | 1.00 | 1.661/0.257/-2.205 | 0.74 / 0.70 |
| unstable | 0 | clean | -0.025 (-0.040) | 0.00 | 0.235/0.672/-0.262 | 0.75 / 0.78 |
| unstable | 0.01 | plain | -0.026 (-0.040) | 0.00 | 0.225/0.675/-0.249 | 0.75 / 0.78 |
| unstable | 0.01 | corrected | -0.021 (-0.040) | 0.00 | 0.282/0.675/-0.315 | 0.76 / 0.78 |
| unstable | 0.05 | plain | -0.021 (-0.040) | 0.00 | 0.077/0.699/-0.076 | 0.70 / 0.78 |
| unstable | 0.05 | corrected | +1.759 (-0.040) | 1.00 | 1.927/0.479/-2.261 | 0.76 / 0.78 |
| unstable | 0.05 | sham | -0.017 (-0.040) | 0.00 | 0.040/0.640/-0.036 | 0.63 / 0.78 |
| unstable | 0.05 | partial | +0.358 (-0.040) | 1.00 | 1.006/0.578/-1.168 | 0.78 / 0.78 |

## E3 noise audit, MONOTONE arch (stage-10 I5 protocol: eta=5% SD v, 100 fixed epochs; arms x checkpoint; mean over seeds x types)
| arm | ckpt | seeds | stable share | false-stable | coll (seed-sum) | test rho ens | f_s | f_dv | f_v | margin | D2 disagree (margin vs D-hat) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N-clean | sel | 1 | 0.000 | .000 | 230 | -0.238 | 0.004 | 0.041 | -0.009 | -0.0032 | .614 |
| N-clean | final | 1 | 0.000 | .000 | 230 | -0.238 | 0.004 | 0.041 | -0.009 | -0.0032 | .614 |
| N-plain | sel | 1 | 0.000 | .000 | 230 | -0.238 | 0.004 | 0.041 | -0.009 | -0.0032 | .614 |
| N-plain | final | 1 | 0.000 | .000 | 230 | -0.238 | 0.004 | 0.041 | -0.009 | -0.0032 | .614 |
| N-corr | sel | 1 | 0.000 | .000 | 230 | -0.241 | 0.004 | 0.041 | -0.009 | -0.0032 | .622 |
| N-corr | final | 1 | 0.000 | .000 | 230 | -0.241 | 0.004 | 0.041 | -0.009 | -0.0032 | .622 |
| N-sham | sel | 1 | 0.000 | .000 | 230 | -0.242 | 0.004 | 0.041 | -0.009 | -0.0032 | .634 |
| N-sham | final | 1 | 0.000 | .000 | 230 | -0.242 | 0.004 | 0.041 | -0.009 | -0.0032 | .634 |
| N-part50 | sel | 1 | 0.000 | .000 | 230 | -0.241 | 0.004 | 0.041 | -0.009 | -0.0032 | .622 |
| N-part50 | final | 1 | 0.000 | .000 | 230 | -0.241 | 0.004 | 0.041 | -0.009 | -0.0032 | .622 |
D1 [sel]: corrected-sham, healthy cells 3/3: mean d f_s=+0.0000, d f_v=-0.0000 (predicted +,-), both-signs 2/3 -> FALSIFIED(healthy shift absent)
D1 [final]: corrected-sham, healthy cells 3/3: mean d f_s=+0.0000, d f_v=-0.0000 (predicted +,-), both-signs 2/3 -> FALSIFIED(healthy shift absent)
D3 [sel]: partial a=.5 collisions<=clean+2 on all seeds: False; false-stable proxy (stable share) <= plain+.1: True (0.000 vs 0.000); Spearman-in-clean-spread: see test rho column
D3 [final]: partial a=.5 collisions<=clean+2 on all seeds: False; false-stable proxy (stable share) <= plain+.1: True (0.000 vs 0.000); Spearman-in-clean-spread: see test rho column
Comparison with stage-10 I5 (unconstrained U-roll arch): stable share / mean f_v / mean margin, unconstrained -> monotone (sel checkpoint)
| arm | stable share | f_v | margin |
|---|---|---|---|
| N-clean | 0.017 -> 0.000 | -0.032 -> -0.009 | -0.0610 -> -0.0032 |
| N-plain | 0.017 -> 0.000 | -0.041 -> -0.009 | -0.0748 -> -0.0032 |
| N-corr | 0.577 -> 0.000 | +0.039 -> -0.009 | -0.5552 -> -0.0032 |
| N-sham | 0.035 -> 0.000 | -0.016 -> -0.009 | -0.0308 -> -0.0032 |
| N-part50 | 0.050 -> 0.000 | +0.027 -> -0.009 | -0.2212 -> -0.0032 |

## E1 causal-target check (one-sided SG, same span/order; labels, splits, folds, replay inputs frozen)
| model (seeds/cv seeds) | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll (dev+test, seed-sum) |
|---|---|---|---|---|---|
| causal U-roll (1/1) | .133/.636/-0.113/.797 | .576/.576/n/a/n/a* | .644/.932/.363/.619 | .203/.201/.159 | 169 |
| causal V-ft (1/1) | .174/.648/-0.028/.804 | .285/.285/n/a/n/a* | .621/.594/.469/.881 | .152/.108/.121 | 133 |
| centred U-roll (5/5) | .831/.782/.800/.741 | .735/.758/.782/.042 | .893/.903/.810/.857 | .053/.063/.040 | 3 |
| centred V-ft (5/5) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 |
Paired differences (Spearman diff, 95% event bootstrap CI; decisive = first row, CV-dev column):
| comparison | dev | CV-dev | test | MAE diff CV-dev |
|---|---|---|---|---|
| causal V-ft - causal U-roll | +0.041[+0.005,+0.078] | n/a | -0.023[-0.063,+0.036] | n/a |
| centred V-ft - centred U-roll | +0.122[+0.067,+0.174] | +0.099[+0.062,+0.148] | +0.036[+0.010,+0.057] | -0.0175 |
| causal V-ft - centred V-ft | -0.779[-0.933,-0.623] | n/a | -0.308[-0.415,-0.212] | n/a |
| causal U-roll - centred U-roll | -0.698[-0.892,-0.506] | n/a | -0.250[-0.402,-0.130] | n/a |
causal V-ft - verified cf (test, reported only): -0.258[-0.369,-0.153], MAE diff +0.0731; centred V-ft - cf: +0.050[+0.032,+0.064]
E1 VERDICT: INCOMPLETE (CV-dev paired comparison unavailable)
