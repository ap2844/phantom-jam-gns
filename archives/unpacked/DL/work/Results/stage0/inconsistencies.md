# Inconsistencies, findings and caveats (Stage 0 / 0B)

Everything below is computed or quoted from the named file; nothing is inferred without saying so.

## 1. Labelling: Subhi's `baseline5_cf_stability_mlp` is not the cf-stability baseline

- The directory `Results/models/baseline5_cf_stability_mlp/` and `Configs/baselines.toml` call it the unconstrained cf-stability MLP. The 15 checkpoints are independent per-controller **monotone** MLPs: `raw_weight` keys in all 15 (True), 4,481 parameters each (True), derivative signs f_s>=0, f_dv>=0, f_v<=0 verified numerically on a supported-state grid for all 15 (True), trained with acceleration MSE + rollout loss (`train.py`).
- Recommended label: `subhi_monotone_independent_rollout`. The verified unconstrained cf baseline is Siddharth's `Results/runs/baseline5_cf_stability_mlp/predictions.json` on HPC (not in either archive): the paired comparison against it is BLOCKED (see `paired_bootstrap.json`).
- Both HANDOFF.md files (identical, inherited from the original handoff) still say 'Nothing has been trained'; `src_main` contains 15 trained checkpoints.

## 2. AR(1) sigma convention differs between the repositories

| controller | rho | Subhi `sigma` (stored) | meaning in his code | stationary SD = sigma/sqrt(1-rho^2) | if fed to canonical replay (stationary convention) as-is, effective innovation SD |
| --- | --- | --- | --- | --- | --- |
| human | 0.99690 | 0.05288 | innovation | 0.6726 | 0.00416 (x0.079) |
| ACC-min | 0.99734 | 0.06113 | innovation | 0.8386 | 0.00446 (x0.073) |
| ACC-max | 0.99677 | 0.03377 | innovation | 0.4206 | 0.00271 (x0.080) |

- Subhi (`idm_ar1.py`): Kalman `Q = diag(0, sigma^2)`, replay `xi <- rho*xi + N(0, sigma)`, initial `xi ~ N(0, sigma/sqrt(1-rho^2))`: `sigma` is the **innovation** SD. Siddharth (`baseline4.py`, `replay.py`, `Docs/model_spec.md`): `sigma` is the **stationary** SD, innovation = `sigma*sqrt(1-rho^2)`.
- Other fit differences: Subhi bounds rho in [0.80, 0.99999] and innovation sigma in [0.03, 0.30] (ACC-max fitted innovation 0.0338 is 0.0038 above the lower bound, not flagged at bound by his 1e-4 test); Siddharth bounds rho in [0, 0.9999] and log stationary sigma in [-8, 3]. Initial Kalman covariance differs (Subhi P_vv=1.0 on the first observation; Siddharth P_vv=0.02^2).
- Validation of my port of `idm_ar1_replay.py` against his stored per-seed D_hat: max abs difference 2.22e-15 over 84 pairs x 20 seeds (his replay is internally consistent with his convention).
- Pooled test Spearman / MAE vs D of the IDM+AR(1) variants (20-seed means): stored_subhi_baseline4_mean_of_20: 0.097 / 0.121; canonical_noise_converted_stationary_sigma_mean_of_20: 0.069 / 0.118; canonical_noise_innovation_sigma_misread_as_stationary_mean_of_20: 0.765 / 0.116. Feeding Subhi's innovation sigma into the canonical (stationary) replay silently removes ~92% of the noise and gives ~the deterministic IDM score.

## 3. IDM simulator: Subhi's replay differs from the canonical replay

Subhi's fitted IDM parameters (`idm_parameters.json`) were replayed through (a) a port of his `idm_replay.py` (float64), validated against his stored `baseline3_dhat_amendment3_test.csv` (max abs diff 8.9e-16), and (b) the canonical numpy replay. Pooled test Spearman / MAE vs D:

| variant | Spearman | MAE |
| --- | --- | --- |
| stored_subhi_baseline3 | 0.6967 | 0.1114 |
| port_subhi_idm_replay_float64_recorded_start | 0.6967 | 0.1114 |
| port_subhi_float64_simulated_start_level | 0.7708 | 0.1159 |
| canonical_replay_np_float64 | 0.7708 | 0.1159 |
| canonical_replay_np_float32 | 0.7707 | 0.1159 |
| port_subhi_with_calibration_gap_update | 0.7081 | 0.1090 |

Attribution (per-pair absolute D_hat differences, 84 test pairs):

| comparison | max | mean |
| --- | --- | --- |
| port_vs_stored (should be ~0: validates the port) | 8.882e-16 | 7.401e-17 |
| canonical_f32_vs_stored | 1.155e-01 | 2.916e-02 |
| attribution_start_level (port recorded-start vs port simulated-start) | 1.155e-01 | 2.915e-02 |
| attribution_update_formulation (port simulated-start f64 vs canonical f64) | 4.123e-13 | 9.344e-14 |
| attribution_precision (canonical f64 vs canonical f32) | 1.572e-04 | 4.681e-05 |
| attribution_calibration_gap_update (port recorded vs port with idm.py gap update) | 6.651e-03 | 2.526e-03 |

- **Dominant cause:** Subhi's `replay_event_pair` computes `D_hat = (foll_start_recorded - min_simulated)/lead_depth`, i.e. it uses the *recorded* follower start level, whereas the registered/canonical rule applies R2 to the *simulated* series (start level = mean of the simulated speed over [window_start, t_fall)). With the simulated start level his port equals the canonical replay to ~1e-13 (float64), so the update equations (speed first, gap by recorded leader displacement) are mathematically identical to the canonical ones.
- Float32 (canonical) vs float64: max 1.6e-04 in D_hat.
- His `still_falling_at_boundary` flag is a negative linear trend over the last <=5 s (37/84 pairs for his IDM; 82/84 pairs with >=1 seed for his AR(1)); the canonical flag is the strict 'end below every earlier sample' test of R2 (0/84 for the canonical IDM replay here). The flags are not comparable.
- **Calibration vs replay gap update:** `idm.py` (calibration rollout) advances the gap with `dt*(v_lead[i+1] - v_new)`; the replay advances it with the recorded leader displacement `x_lead[i+1]-x_lead[i]` (the pair table's `x_lead` is the trapezoid integral of `v_lead`). These differ by `dt*(v_lead[i+1]-v_lead[i])/2` per step. On the test windows the two updates give simulated speeds up to 0.156 m/s and gaps up to 0.45 m apart; the pooled D_hat Spearman moves from 0.697 to 0.708. The stored `speed_rmse` of each fit is reproduced with the calibration update:

| controller | stored RMSE | recomputed (calibration update) | recomputed (replay update) | params at bound |
| --- | --- | --- | --- | --- |
| human | 0.596944 | 0.596944 | 0.596718 | s0_m |
| ACC-min | 0.502564 | 0.502564 | 0.507656 | v0_mps, b_mps2 |
| ACC-max | 0.466026 | 0.466026 | 0.467382 | v0_mps, s0_m |

- Several fitted IDM parameters sit on their bounds (table).

Per-type Spearman vs D (test): human: Subhi stored 0.976 | canonical replay of Subhi params 0.738 | Siddharth stored (Results/learned/pass1.json) 0.752941176471; ACC-min: Subhi stored 0.539 | canonical replay of Subhi params 0.652 | Siddharth stored (Results/learned/pass1.json) 0.651014170603; ACC-max: Subhi stored 0.857 | canonical replay of Subhi params -0.095 | Siddharth stored (Results/learned/pass1.json) -0.095238095238. Replayed canonically, Subhi's IDM parameters reproduce Siddharth's stored baseline-3 per-type ranking closely (the stored Siddharth values come from his own fit, whose parameters are not in the archive, so identical parameters are NOT verified); Subhi's *stored* baseline-3 numbers differ from both because of the recorded-start-level deviation above. His baseline-3 ranking is therefore not directly comparable with Siddharth's or with the canonical replay of the monotone checkpoints.

## 4. Training-protocol differences (see `model_identity_manifest.json` for the full table)

| aspect | Subhi | Siddharth |
| --- | --- | --- |
| architecture | 3 independent MonotoneAccelerationMLPs (3-64-64-1, tanh), 4,481 params each, 13,443 per system | 1 shared-weight MonotonicDrift: shared positive matrices, controller-specific biases, 4,739 params (models.py, Docs/model_spec.md) |
| positive-weight init | effective weights ~ U(0, 1/n_in) then inverse softplus (monotone_mlp.py) | effective weights ~ U(0.5/n_in, 1.5/n_in) (models.py: row sums near 1) |
| input normalisation | per controller type, mean/std of that type's gradient-training rows (np std, float32 stored) | one global mean/scale over all training rows (training.py: scale=max(std,1e-5)) |
| training objective | acc_weight*MSE(acc, 4096 random rows) + rollout_weight*rollout loss; weights 1.0/1.0 (Configs/baselines.toml); rollout loss itself is 0.5*(speed+gap normalised MSE) | primary: acceleration MSE only (rollout training optional, off for the primary seeds per model_spec.md) |
| rollout length | HARD-CODED 81 samples / 80 transitions (30 warm-up + 50 scored) in train.py; config key rollout_horizon_steps=50 is read but unused | n/a for primary; optional rollout training uses 50 steps, 256 segments |
| steps per epoch | 300 (fixed, Configs/baselines.toml steps_per_epoch) | min(ceil(N_train/4096), cap): N_train(all types, rebuilt) = 298348 -> 73 |
| batch / optimiser | Adam lr 1e-3, weight_decay 0.0, batch 4096 (+256 rollout segments), grad clip 10 | Adam lr 1e-3, weight_decay 0, batch 4096, grad clip 10 |
| epochs / early stopping | max 100, patience 10 on combined validation loss; actual epochs per history: human: s0: 78 ep (best 68); s1: 53 ep (best 43); s2: 73 ep (best 63); s3: 62 ep (best 52); s4: 64 ep (best 54) | ACC-min: s0: 91 ep (best 81); s1: 100 ep (best 91); s2: 84 ep (best 74); s3: 100 ep (best 95); s4: 89 ep (best 79) | ACC-max: s0: 32 ep (best 22); s1: 29 ep (best 19); s2: 28 ep (best 18); s3: 29 ep (best 19); s4: 32 ep (best 22) | audit arms: 100 actual epochs, patience disabled; best-validation and final-epoch checkpoints kept |
| validation / selection | acc MSE over all validation rows + rollout loss on <=256 fixed segments (combined val_total); ACC-max validation = 2,400 rows / 16 segments | clean acceleration MSE on the registered validation set |
| validation sets | ACC-min: platoon8 (val split); human: last 15% of platoon3 train; ACC-max: last 15% of platoon4 train; 60 s buffer | same time-block rule (learn_data.learning_splits); see row counts below |
| row counts (train/val/test) | {'human': [50334, 7337, 49714], 'ACC-min': [224014, 37744, 115559], 'ACC-max': [24000, 2400, 13172]} | {'human': [50334, 7337, 49714], 'ACC-min': [224014, 37744, 115559], 'ACC-max': [24000, 2400, 13172]} |
| seeds | 0-4 per controller (seed k = {human_k, ACC-min_k, ACC-max_k}); torch.manual_seed + numpy default_rng(seed) | 0-4 (torch.manual_seed + numpy) |
| checkpoint contents | model_state_dict (incl. input_mean/std buffers), input_mean/std, controller_type, seed, best_validation_loss, history | not in the archive (HPC only) |

## 5. Reproduction notes and environment

- PyTorch **and** the scipy `cython_blas` extension are blocked by the Windows Application Control policy, so `scipy.signal`, `scipy.integrate`, `scipy.stats` cannot be imported. `phantomjam/stage0/scipy_shim.py` provides numpy ports (savgol_filter mode='interp', cumulative_trapezoid, rankdata) that are installed automatically; the frozen modules are unmodified. The rebuilt pair table matches STATE.md (539,147 rows / 867 chunks) and every frozen event count; the shim's savgol/rankdata equivalence to scipy is verified by polynomial-reproduction and tie-handling tests but could NOT be checked against scipy itself.
- The frozen modules write into committed `Results/` paths. On Windows they write CRLF line endings, so every regenerated file is byte-different from the committed LF file: `Results/events_v4/astazero/summary.json` (identical after line-ending normalisation: True), `Results/events_v4/astazero/summary.md` (identical after line-ending normalisation: True), `Results/events_v4/summary.md` (identical after line-ending normalisation: False), `Results/stats/drop_report.json` (identical after line-ending normalisation: True). `Results/events_v4/summary.md` (all-campaign overview) differs in content because the other campaigns' parquets do not exist here. All were restored byte-for-byte from `src_sidold`; the regenerated copies are in `Results/stage0/s1_regenerated/`.
- Subhi's checkpoints were recomputed in float32 numpy; best_validation_loss agrees to 4.4e-06 relative (max, human_seed_0). That residual is float32 summation-order noise (torch vs numpy BLAS) amplified by the 80-step rollout, not a data/split mismatch (input statistics are bit-identical).
