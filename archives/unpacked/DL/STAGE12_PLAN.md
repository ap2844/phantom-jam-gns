# STAGE 12 PLAN (written BEFORE any stage-12 code was run; 2026-12-01)

Package `work/Src/phantomjam/stage12`, configs `work/Configs/stage12`, outputs `work/Results/stage12`, launcher
`scripts/run_stage12.ps1` (waits for `work/Results/stage11/PIPELINE_DONE.txt`). AstaZero only. Frozen prereg / extraction /
splits / events_v4 and every existing Results/stageN dir are read-only. Model choice on dev / CV-dev only; test is reported,
never decides. Reuse: stage10 `train_g` / `fit_slot` / `save_run` / sweep waves / `evaluate` / `evalcore` / `margins` / `summarize.noise_section`,
stage4 folds + `run_pool`, stage0 replay + `compare.paired_bootstrap`, stage1 `AccNet("monotone")`.

## E1  Causal-filter check (is the V-ft lead an artefact of a non-causal acceleration target?)
Why it matters: the stored target `a` is the CENTRED 11-sample Savitzky-Golay derivative (order 2) of the follower speed, i.e. it uses
5 future samples. A vehicle-conditioned net could exploit that.
- Causal target `a_c(t)`: one-sided SG, same span (11 samples = 1.0 s) and order (2): LS quadratic on v[t-10..t], derivative at the LAST
  point (weights = row 1 of pinv of the design matrix with x = -10..0, divided by dt). First 10 samples of a file: expanding window (>=3
  points, order 2); sample 1: backward difference; sample 0: copy of sample 1 (only file starts; count reported). Recomputed from the raw
  OpenACC files with the frozen pipeline (same files, same row selection). A self-check recomputes the CENTRED `a` the same way and must
  equal the stored column (max abs diff < 1e-6) before the causal column is used.
- Training inputs (gap, dv, v) are raw (unsmoothed) in the frozen table, so no smoothed input exists to replace; only `a` changes.
  events_v4 D labels, splits, CV folds and the replay inputs stay the frozen / original ones (replay never reads `a`).
- Runs (identical protocol to stage1 U-roll / stage6 V-ft: lr 1e-3, 100 ep, patience 10 / fine-tune lr 3e-4, 30 ep, patience 5,
  include_parent, 5 seeds x 3 controllers, acc + rollout loss): `C-U-roll` (parent), `C-V-ft` (fine-tuned per follower vehicle on `C-U-roll`),
  full-data and CV-dev (leave-one-run-out, stage4 folds, fold-trained causal parents).
- Rule (mechanical): the V-ft lead SURVIVES iff paired(causal V-ft - causal U-roll) on CV-dev pooled (ensemble over 5 seeds, event bootstrap
  1000) has Spearman-diff CI lo > 0. Reported (not decisive): causal V-ft vs verified cf baseline on test (paired, work/Inputs/cf_baseline_predictions.json);
  causal vs centred V-ft (paired; dev, CV-dev, test); causal U-roll vs centred U-roll; collisions.

## E2  Synthetic known-answer noise experiment
Linear law  a = f_s (s - s0) + f_dv dv + f_v v  (= f_s (s - s*(v)) + f_dv dv with s*(v) = s0 + (|f_v|/f_s) v), dv = v_leader - v, dt = 0.1,
semi-implicit Euler (v' = max(v + dt a, 0), x' = x + dt v'), speed floor 0, leader = random sum of sinusoids + OU speed, small acceleration noise.
Margin m = 0.5 f_v^2 - f_dv f_v - f_s (stable iff m >= 0). Regimes (f_dv = 0.6, f_v = -0.3; f_s = 0.5 f_v^2 + f_dv|f_v| - m):
  stable m = +0.12 | near-boundary m = -0.005 (truly unstable, but closer to the boundary than the noise-induced shift) | unstable m = -0.04.
Arms (eta in {1 %, 5 %} of the SD of v): clean; plain (v~ = v + d, dv~ = dv - d, target a); corrected (target a - d/dt); sham (target a - d'/dt, d' independent);
partial (target a - 0.5 d/dt). 20 independent simulated datasets per cell for the linear fit, 5 seeds for the tanh MLP 3-32-32-1 (Adam, MSE).
Readouts: coefficients / Jacobian, margin and its sign error (false-stable = truly unstable but m^ >= 0; false-unstable the reverse), simulated string
amplification (4 followers, leader speed dip) of the fitted law vs the true law, analytic check
w_corr - w_plain = -(alpha/dt) Cov(x~)^-1 Cov(x~, d) (must hold to <1e-6 with the sample moments; population form Cov(x~,d) = sigma^2 (0,-1,1,0)).
Pre-declared predictions (mechanical verdicts):
 P1 corrected shifts the margin UP versus plain in every regime at eta = 5 % (paired over datasets, >= 90 % of datasets), and in the near-boundary regime
    the false-stable rate of corrected exceeds plain's by >= 0.2 (i.e. the correction flips unstable -> stable) at eta = 5 %.
 P2 sham ~ plain: |mean margin shift (sham - plain)| < 0.25 |mean margin shift (corr - plain)| and |false-stable(sham) - false-stable(plain)| <= 0.1.
 P3 analytic identity holds (max abs error < 1e-6 on the sample moments).
 P4 stable regime stays classified stable for every arm (false-unstable rate <= 0.1).
Verdict per prediction = HOLDS / FAILS; MLP margins and amplification are reported, with the same P1/P2 tests applied to the MLP as secondary.

## E3  Noise audit with the monotone architecture
Stage-10 I5 repeated with `weights = "monotone"` (softplus-positive weights, independent net per controller type, stage1 `AccNet`, acc + rollout loss),
arms clean / plain / corrected / sham / partial 0.5, eta = 5 %, 100 fixed epochs (no early stopping), 5 seeds, selected + final checkpoints,
margin / derivative readout on supported states. Run through the stage-10 queue code under item id `I5` (so the stage-10 noise table + D1/D3 rules
are applied verbatim to `Results/stage12/I5`). Reported next to the stage-10 U-roll I5 table (stable share, false-stable, mean f_s, f_dv, f_v, margin).
Rule: monotone nets have f_s, f_dv >= 0, f_v <= 0 by construction; D1 verdict (corrected - sham shift of f_s up and f_v down in healthy cells) and the stable
share vs clean are reported mechanically. Expectation (pre-declared, not decisive): the corrected arm still raises the stable share vs clean/sham,
but the monotone class limits the sign-error range (false-stable share <= the unconstrained one).

## Execution
Order E2 -> E3 -> E1, <= 14 workers, resumable (markers), a failed step is retried once with half the workers, then
`STAGE12_SUMMARY.md` (<= 120 lines) + `STAGE12_DONE.txt`. Estimated cost: E2 ~0.3 CPU-h, E3 ~18 CPU-h, E1 ~18 CPU-h (~3 h wall at 14 workers).
