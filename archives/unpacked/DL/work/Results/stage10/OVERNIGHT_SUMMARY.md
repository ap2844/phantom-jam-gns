# OVERNIGHT SUMMARY (auto-generated; test reported, never used for decisions)

Rule: ADVANCE iff dev-ens pooled rho >= V-ft+.01, paired CI lo > -.01, CV-dev ACC-min diff >= 0, MAE (dev, CV) not worse by > .002, collisions (seeds x dev+test) <= V-ft. rho cells = all/human/ACC-min/ACC-max, '*' = failed replays; coll = non-positive-gap trajectories.
Queue: 17 steps ok; FAILED steps: none; items not started: none

## I1 A3: V-ft-shrink (L2 pull to parent) lambda 0.1/1/10
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| V-ft-shrink0.1 (5s/5cv) | .918/.927/.920/.783 | .826/.903/.894/-0.021 | .917/.929/.869/.810 | .034/.050/.034 | 2 | -0.036[-0.060,-0.014] | -0.008[-0.029,+0.009] (min +0.001) | -0.012[-0.030,+0.002] | .807/.549/.740 | no:dev<+.01,CIlo,MAE,CV-MAE A3:fail |
| V-ft-shrink1 (5s/5cv) | .897/.867/.894/.755 | .810/.939/.874/.028 | .910/.926/.850/.810 | .042/.053/.035 | 2 | -0.056[-0.093,-0.029] | -0.025[-0.052,-0.004] (min -0.020) | -0.019[-0.039,-0.001] | .799/.546/.722 | no:dev<+.01,CIlo,MAE,CV-min,CV-MAE A3:fail |
| V-ft-shrink10 (5s/5cv) | .866/.867/.843/.867 | .758/.794/.814/.028 | .903/.903/.831/.833 | .048/.060/.037 | 3 | -0.087[-0.148,-0.042] | -0.077[-0.129,-0.036] (min -0.080) | -0.026[-0.045,-0.005] | .890/.535/.717 | no:dev<+.01,CIlo,MAE,CV-min,CV-MAE,coll A3:fail |

## I2 B2: V-ft-bound (scaled tanh output)
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| V-ft-bound (5s/5cv) | .951/.867/.943/.979 | .783/.467/.887/-0.007 | .923/.882/.870/1.000 | .026/.053/.028 | 30 | -0.003[-0.009,+0.003] | -0.051[-0.110,-0.007] (min -0.006) | -0.006[-0.024,+0.007] | .963/.437/.678 | no:dev<+.01,CV-min,CV-MAE,coll B2:fail |

## I3 A2: V-ft-leader / V-ft-pair
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| V-ft-leader (5s/0cv) | .864/.842/.829/.979 | n/a | .892/.838/.801/.929 | .047/n/a/.039 | 2 | -0.089[-0.166,-0.042] | n/a (min n/a) | -0.037[-0.061,-0.013] | .943/n/a/.736 | no:dev<+.01,CIlo,MAE A2:leader gain<=0 (consistent) |
| V-ft-pair (5s/0cv) | .856/.842/.816/.979 | n/a | .918/.903/.850/.976 | .047/n/a/.035 | 3 | -0.097[-0.176,-0.035] | n/a (min n/a) | -0.011[-0.037,+0.010] | .935/n/a/.754 | no:dev<+.01,CIlo,MAE,coll A2:leader gain<=0 (consistent) |
position check: 10 runs, 3 distinct platoon orders, positions per vehicle {'Audi(A6)': 3, 'BMW(X5)': 1, 'Mercedes(AClass)': 3, 'Tesla(Model3)': 3}, follower x position testable = False

## I4 B1: activation: softplus / silu
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| U-roll-softplus (5s/0cv) | .773/.818/.756/.741 | n/a | .829/.924/.822/.548 | .064/n/a/.059 | 19 | -0.180[-0.278,-0.099] | n/a (min n/a) | -0.100[-0.174,-0.027] | .716/n/a/.831 | no:dev<+.01,CIlo,MAE,coll B1:fail |
| U-roll-silu (5s/0cv) | .830/.758/.798/.769 | n/a | .892/.903/.823/.714 | .053/n/a/.042 | 5 | -0.123[-0.194,-0.068] | n/a (min n/a) | -0.037[-0.057,-0.013] | .735/n/a/.738 | no:dev<+.01,CIlo,MAE,coll B1:fail |
| V-ft-softplus (5s/0cv) | .908/.867/.901/.832 | n/a | .915/.862/.866/.976 | .044/n/a/.041 | 7 | -0.045[-0.084,-0.017] | n/a (min n/a) | -0.014[-0.041,+0.011] | .906/n/a/.776 | no:dev<+.01,CIlo,MAE,coll B1:fail |
| V-ft-silu (5s/0cv) | .933/.818/.932/.881 | n/a | .929/.888/.894/.833 | .031/n/a/.032 | 3 | -0.020[-0.037,-0.004] | n/a (min n/a) | -0.000[-0.016,+0.021] | .912/n/a/.753 | no:dev<+.01,CIlo,MAE,coll B1:fail |

## I5 D1/D3: noise audit (eta 5 % SD v), U-roll architecture, fixed 100 epochs
(arms: see noise table below)

## I9 C2: V-ft-lik (AR(1) Gaussian likelihood)
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| V-ft-lik (5s/0cv) | .944/.939/.936/.986 | n/a | .926/.900/.859/.976 | .028/n/a/.028 | 0 | -0.009[-0.019,-0.001] | n/a (min n/a) | -0.003[-0.016,+0.006] | .963/n/a/.700 | no:dev<+.01,CIlo,MAE |

## I5 D1/D3 noise audit (U-roll arch, eta=5% SD v, 100 fixed epochs; arms x checkpoint; mean over seeds x types)
| arm | ckpt | seeds | stable share | false-stable | coll (seed-sum) | test rho ens | f_s | f_dv | f_v | margin | D2 disagree (margin vs D-hat) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N-clean | sel | 5 | 0.017 | .000 | 3 | .887 | 0.067 | 0.200 | -0.032 | -0.0610 | .127 |
| N-clean | final | 5 | 0.017 | .000 | 1 | .857 | 0.079 | 0.177 | -0.038 | -0.0753 | .118 |
| N-plain | sel | 5 | 0.017 | .000 | 3 | .855 | 0.070 | 0.158 | -0.041 | -0.0748 | .122 |
| N-plain | final | 5 | 0.017 | .017 | 2 | .808 | 0.078 | 0.160 | -0.050 | -0.0838 | .104 |
| N-corr | sel | 5 | 0.577 | .568 | 0 | .460 | 0.087 | 2.409 | 0.039 | -0.5552 | .466 |
| N-corr | final | 5 | 0.387 | .378 | 0 | .654 | 0.511 | 0.415 | -0.612 | -2.4662 | .284 |
| N-sham | sel | 5 | 0.035 | .026 | 12 | .867 | 0.048 | 0.218 | -0.016 | -0.0308 | .112 |
| N-sham | final | 5 | 0.033 | .025 | 0 | .874 | 0.055 | 0.209 | -0.029 | -0.0340 | .154 |
| N-part50 | sel | 5 | 0.050 | .050 | 5 | .575 | 0.075 | 1.071 | 0.027 | -0.2212 | .398 |
| N-part50 | final | 5 | 0.235 | .226 | 0 | .794 | 0.175 | 0.581 | -0.195 | -0.2411 | .265 |
D1 [sel]: corrected-sham, healthy cells 12/15: mean d f_s=+0.0442, d f_v=+0.0647 (predicted +,-), both-signs 7/12 -> FALSIFIED(healthy shift absent)
D1 [final]: corrected-sham, healthy cells 15/15: mean d f_s=+0.4532, d f_v=-0.5148 (predicted +,-), both-signs 10/15 -> FALSIFIED(healthy shift absent)
D3 [sel]: partial a=.5 collisions<=clean+2 on all seeds: True; false-stable proxy (stable share) <= plain+.1: True (0.050 vs 0.017); Spearman-in-clean-spread: see test rho column
D3 [final]: partial a=.5 collisions<=clean+2 on all seeds: True; false-stable proxy (stable share) <= plain+.1: False (0.225 vs 0.017); Spearman-in-clean-spread: see test rho column

## I6 C1 AR(1) replay of V-ft (draws per seed; stationary sigma, rho from dev residuals)
| model | split | rho det | rho per-draw mean+-sd [min,max] | rho of mean D-hat | rho of median D-hat | MAE det -> mean D-hat | bias(mean-det) |
|---|---|---|---|---|---|---|---|
| seed0 | dev | 0.948 | 0.802+-0.038 [0.655,0.889] | 0.935 | 0.942 | 0.0270 -> 0.0328 | +0.0039 |
| seed0 | test | 0.928 | 0.853+-0.024 [0.787,0.899] | 0.921 | 0.927 | 0.0272 -> 0.0289 | +0.0027 |
| ensemble | dev | 0.953 | 0.907+-0.015 [0.866,0.937] | 0.942 | 0.944 | 0.0251 -> 0.0313 | +0.0042 |
| ensemble | test | 0.929 | 0.910+-0.009 [0.893,0.930] | 0.922 | 0.922 | 0.0266 -> 0.0282 | +0.0034 |
C1 verdict (dev ens): per-draw rho lower than deterministic: True; mean D-hat biased upward: True

## I7 E1 D noise ceiling (OXTS-like 2 cm/s speed noise through the frozen R2 rule; dip-rule sensitivity R2 vs R0)
recompute |D_R2 - D| max 0.0000; draws 200; V-ft test rho .929
| set | n | test-retest rho | ceiling sqrt(rel) | rho(D, noisy D) mean [p05] | rho(D, D_R0) | ceiling via rule sens. |
|---|---|---|---|---|---|---|
| dev | 150 | 0.999 | 1.000 | 0.986 [0.985] | 0.926 | 0.962 |
| test | 84 | 0.999 | 0.999 | 0.999 [0.999] | 0.990 | 0.995 |
| all | 234 | 0.999 | 1.000 | 0.990 [0.989] | 0.949 | 0.974 |
sensitivity sigma=0.05 m/s: test ceiling 0.998 (test-retest 0.996), dev ceiling 0.999
sensitivity sigma=0.1 m/s: test ceiling 0.994 (test-retest 0.989), dev ceiling 0.995
V-ft within .02 of the measurement-noise ceiling (test): False

## I8 E3/D2 margin benchmarks (stable share = share of per-speed-bin equilibria with m >= 0; R4: ACC-min < ACC-max; R5: human > ACC)
| model | share h / min / max | mean margin h / min / max | R4 pass (seeds) | R5 pass (seeds) | human read unstable |
|---|---|---|---|---|---|
| U-roll | .029/.000/.050 | -0.017/-0.071/-0.056 | 2/5 | 1/5 | .971 |
| V-ft | .022/.006/.064 | -0.017/-0.078/-0.085 | 4/5 | 1/5 | .978 |
| M-roll | .103/.000/.000 | -0.002/-0.057/-0.009 | 0/5 | 4/5 | .897 |
| N-clean | .027/.000/.025 | -0.021/-0.090/-0.069 | 1/5 | 1/5 | .973 |
| N-plain | .029/.000/.025 | -0.022/-0.095/-0.101 | 1/5 | 1/5 | .971 |
| N-corr | .821/.600/.250 | +0.012/+0.027/-1.973 | 2/5 | 5/5 | .179 |
| N-sham | .000/.000/.100 | -0.016/-0.071/-0.003 | 4/5 | 0/5 | 1.000 |
| N-part50 | .025/.000/.128 | -0.012/-0.045/-0.617 | 2/5 | 1/5 | .975 |

## A4 ensemble V-ft + V-emb (seed-wise mean), A5 per-vehicle isotonic calibration (fit on CV-dev only), E2 within-cell rho
| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] | E2 within dev/cv/test | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V-ft (5s/5cv) | .953/.879/.947/.986 | .834/.515/.894/.105 | .929/.924/.871/.976 | .025/.046/.027 | 2 | ref | ref (min n/a) | ref | .966/.488/.704 | (reference) |
| V-emb (5s/5cv) | .948/.927/.937/.951 | .874/.794/.877/.490 | .921/.900/.880/.976 | .028/.043/.031 | 11 | -0.005[-0.022,+0.009] | +0.039[-0.032,+0.141] (min -0.017) | -0.008[-0.025,+0.009] | .961/.635/.728 | no:dev<+.01,CIlo,MAE,CV-min,coll |
| A4 V-ft+V-emb (5s/5cv) | .953/.952/.944/.965 | .861/.709/.891/.392 | .930/.897/.877/.976 | .026/.043/.028 | 12 | +0.000[-0.008,+0.008] | +0.026[-0.009,+0.074] (min -0.003) | +0.001[-0.009,+0.012] | .965/.639/.701 | no:dev<+.01,CV-min,coll |
| A5 split | rho before -> after | MAE before -> after | verdict |
|---|---|---|---|
| CV-dev (LORO-calibrated) | 0.834 -> 0.770 | 0.0459 -> 0.0578 | fail (MAE down, rho not worse by >.01) |
| test (map from CV-dev) | 0.929 -> 0.932 | 0.0266 -> 0.0283 | fail (MAE down, rho not worse by >.01) |
E2: last-but-one cell group of every table above = mean within-(type x vehicle) Spearman (dev/cv/test), see E2 column.
