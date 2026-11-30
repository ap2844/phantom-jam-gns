# Person 2 progress tracker

Audit date: 1 Dec 2026. Method: read-only audit of `origin/main` (checked out in a separate worktree), the local working copy, and the test suite. Nothing was trained, no data or code was changed. Status words: planned, implemented, executed, tested, validated. "Validated" means checked against an independent reference or the prereg; nothing here reaches it yet.

## 1. Repo identity

| Item | Value |
| --- | --- |
| Remote | `origin` = github.com/subhisabharwal/phantom-jam-gns (fetch and push) |
| Branch | `main` |
| Local HEAD at audit start | `e65026d` "Add baseline 1-4 results and evaluation outputs" |
| `origin/main` | `c73df05` "Add AR1 stochastic acceleration module and tests" |
| Local vs remote | Local `main` is **4 commits behind** `origin/main` (0 ahead). The local tracking ref was stale until `git fetch`. |
| Uncommitted local state | `M Results/events_v4/summary.md`; untracked `Docs/model_spec.md`, `Results/smoke_test/`, `Src/phantomjam/{ar1_noise,baselines_12,stochastic_ar1,test_stochastic_ar1}.py`, `test_monotone_mlp.py`; one stash `10eec88` |

| Commit | Exists | Ancestor of local HEAD (`e65026d`) | Ancestor of `origin/main` |
| --- | --- | --- | --- |
| `293d578` Person 1 freeze ("Person 2 start section, slide 15 count, X2 note") | yes | **yes** | yes |
| `de1cacc` Baseline 5 trained models and histories | yes, after fetch (absent locally before) | **no** | yes |
| `c73df05` AR(1) stochastic module and tests | yes, after fetch (absent locally before) | **no** | yes |

Reading: the freeze `293d578` is an ancestor of both, so everything built so far sits on the frozen data and rules. `de1cacc` and `c73df05` are on the remote only; the local copy has not seen Baseline 5 or the committed AR(1) module until it is pulled. A plain `git pull` will stop on the untracked local `stochastic_ar1.py` and `test_stochastic_ar1.py` (the local `stochastic_ar1.py` has 201 lines, the committed one 216).

Data present locally: `Data/processed/astazero/pairs.parquet` (539,147 x 16, 29,340,629 bytes) and `events_v4.parquet`.

## 2. Status

| Component | Present | Executed | Tested | Evidence |
| --- | --- | --- | --- | --- |
| Setup and tests | yes | executed | tested (83 of 85 pass; 2 pre-existing failures, see 3.6) | pytest run 1 Dec 2026 on `c73df05`, CPU, Python 3.12.10, pinned numpy 2.5.5 / pandas 3.1.1 / scipy 1.18.1, torch 2.15.0+cpu |
| B1 type only | yes | executed | not tested (no unit test) | `Results/baselines_12/baseline1_*`; script `Src/phantomjam/baselines_12.py` is **untracked, not on origin** |
| B2 short gap | yes | executed | not tested | `Results/baselines_12/baseline2_*`, `fit_metadata.json` (h* 1.229); same untracked script |
| B3 IDM | yes | executed | not tested | `Src/phantomjam/idm.py`, `idm_replay.py`; `Results/models/baseline3_idm/` (params, D_hat, scores) |
| B4 IDM + AR(1) | yes | executed | not tested | `Src/phantomjam/idm_ar1.py`, `idm_ar1_replay.py`; `Results/models/baseline4_idm_ar1/` |
| B5 MLP training | yes, 15 checkpoints | executed | not tested | `Src/phantomjam/train.py`, `training_data.py`; `Results/models/baseline5_cf_stability_mlp/*.pt`, commit `de1cacc`. **Architecture does not match its config, see 3.1** |
| D_hat replay, B1, B2 | yes (formula on h or type share) | executed | not tested | `D_hat` columns in `baseline{1,2}_predictions_test.csv`, 84 pairs |
| D_hat replay, B3 | yes | executed | not tested | `baseline3_dhat_amendment3_test.csv`, 84 pairs, v4 rule R2 |
| D_hat replay, B4 | yes | executed | not tested | `baseline4_dhat_amendment3_test.csv`, 84 pairs, per-seed columns |
| D_hat replay, B5 | outputs only | executed | not tested | `baseline5_dhat_amendment3_test.csv`. **No replay code for the MLP is in the repo**, so it cannot be rerun from git |
| Pass 1 Spearman, B1 | yes | executed (v4 only) | tested via `score_v2` tests | overall 0.611 [0.531, 0.674]; constant within type, so within-type Spearman is undefined |
| Pass 1 Spearman, B2 | yes | executed (v4 only) | as above | overall 0.443 [0.316, 0.567] |
| Pass 1 Spearman, B3 | yes | executed (v4 only) | as above | overall 0.697 [0.584, 0.796] |
| Pass 1 Spearman, B4 | yes | executed (v4 only) | as above | overall 0.097 [-0.045, 0.231] (mean over seeds) |
| Pass 1 Spearman, B5 | yes | executed (v4 only) | as above | overall 0.832 [0.749, 0.903] (5-seed ensemble mean); `baseline5_pass1_verdict.json` says passed |
| `model_spec.md` | yes, two versions | n/a | n/a | implemented, not validated. Tracked `Docs/model_spec` (no extension, 15,875 bytes) and untracked `Docs/model_spec.md` (4,929 bytes) differ; the short one lists optimiser, rollout and seed policy as "not frozen" |
| Margin readout and unit test (IDM m = -0.110, +0.254) | no | not executed | not tested | no margin code in `Src/`. The two values appear only in synthetic Checks (`c3`, `c5`). **planned** |
| Monotone drift MLP | yes | executed (as the B5 networks) | tested, partly | `Src/phantomjam/monotone_mlp.py`; `test_monotone_mlp.py` passes but checks one randomly initialised network at 5 points, not every controller model or trained checkpoint, as the spec asks |
| AR(1) integration | module only | not executed with a drift | module tested | `Src/phantomjam/stochastic_ar1.py` (sampler, Kalman likelihood, `stochastic_acceleration`), 4 unit tests on synthetic data; not called by `train.py` or any replay. **implemented, not integrated** |
| Kalman likelihood | yes, two copies | executed for B4 (IDM residuals) | unit-tested only for the standalone copy | `idm_ar1.py` (used for B4, rho 0.997, sigma 0.05 to 0.06) and `stochastic_ar1.py` (not yet run on data) |
| 60 s rollout | no | not executed | not tested | training rollout horizon is 50 steps (5 s). No 60 s code. **planned** |
| Main-model training (5 seeds) | not separate | see 3.1 | not tested | the five-seed monotone-MLP runs exist but are filed as Baseline 5. No run with AR(1) or the Kalman objective. |
| Pass 1 for the main model | no | not executed as a separate model | n/a | see 3.1 |
| R5 human vs ACC | no | not executed | not tested | no definition of R5 or R4 in the repo (`Docs/`, `HANDOFF.md`, `Configs/`); needs the team's definition |
| R4 headway ordering | no | not executed | not tested | as above |
| Closed-loop error | no | not executed | not tested | not in repo |
| Slides | no Person 2 slides | n/a | n/a | only Person 1's `Docs/viva/progress_deck.pptx` and `viva_21nov.pptx` |
| HANDOFF for Person 3 | no | n/a | n/a | `HANDOFF.md` is Person 1's handoff to Person 2. Person 3's needs (weight decay as an explicit setting, 5 seeds, checkpoints) are in its last section |

### Pass 1 numbers (v4, pooled AstaZero test, 84 pairs from 21 events)

| Predictor | Spearman | 95% interval (events resampled) | MAE |
| --- | --- | --- | --- |
| B1 type only | 0.611 | 0.531 to 0.674 | 0.264 |
| B2 short gap | 0.443 | 0.316 to 0.567 | 0.208 |
| B3 IDM | 0.697 | 0.584 to 0.796 | 0.111 |
| B4 IDM + AR(1) | 0.097 | -0.045 to 0.231 | 0.121 |
| B5 "cf-stability MLP" (monotone, 5-seed mean) | 0.832 | 0.749 to 0.903 | 0.051 |

Source: `*_scores_amendment3_test.csv` and `D_hat_ensemble_scores_amendment3_test.csv`. No AUROC (7 dying pairs, small-type rule not met, X1). I did not recompute any score; these are read from the committed files.

## 3. Discrepancies between the reported work and the repo

3.1 **Baseline 5 is not the cf-stability MLP.** `train.py` builds `MonotoneAccelerationMLP` (softplus-positive weights, input sign flip) for every Baseline 5 checkpoint, and the `.pt` files hold `layer*.raw_weight` parameters. `Configs/baselines.toml` defines Baseline 5 as an unconstrained 3-64-64-1 tanh MLP with no monotonicity. So either the checkpoints are the main model's drift (noise off) under a Baseline 5 name, or the baseline was trained wrongly. This matters for Pass 1: if B5 is the drift of the main model, "model beats B5" is a comparison of the model with itself. Needs a decision before any further training; it is not a change I made.
3.2 **Five seeds and an ensemble, not one deterministic model.** Config has `seed = 0` and lists B5 as deterministic. `train.py` trains seeds 0 to 4 per type, and the reported D_hat is the mean over the five. Per-seed scores are committed (`D_hat_seed_*_scores_amendment3_test.csv`).
3.3 **B4 was scored with Spearman, not accuracy/F1/AUROC.** The repo has Spearman, MAE and intervals for B1 to B5 on the v4 test set. I found no accuracy/F1 output. If a ChatGPT report said otherwise, it does not match these files.
3.4 **Event-level D_hat and Spearman exist only for the v4 test set.** Nothing for v3, v2 or the registered analysis, which `HANDOFF.md` asks to be reported alongside. No scores on the secondary datasets.
3.5 **The 84-pair test set is the v4 pooled test set.** Checked against `events_v4.parquet`: 84 scored pairs with D, 21 events, labels 63 grow / 7 die / 14 dead band. Every baseline's prediction file has exactly the same 84 (event, position) keys.
3.6 **Two tests fail, before and after Person 2's work.** `test_v1_and_v2_outputs_unchanged_byte_for_byte` (`test_events_v3.py`) and `test_v1_v2_v3_unchanged_byte_for_byte` (`test_events_v4.py`) fail on a golden hash. They fail identically at the freeze `293d578` (78 of 80 pass there), with the pinned versions, on Windows. `HANDOFF.md` says 80 pass. Not investigated; likely a platform effect on the synthetic hash, but I have not shown that.
3.7 **Code that produced results is missing from git.** B1 and B2 (`baselines_12.py`) are untracked; no script in the repo produces `baseline5_dhat_*.csv` or `baseline5_pass1_verdict.json`. These results cannot be regenerated from a clone.
3.8 **Frozen result file modified locally.** `Results/events_v4/summary.md` has 18 lines deleted in the working copy (the v1 to v3 and other-campaign rows); the same deletion sits in the stash. It is not committed. A rebuild must restore it byte for byte (pickup check).
3.9 **IDM parameters at bounds.** B3 ACC-min has `v0` at 45 and `b` at 5; human `s0` at 0.5 (`report_params_at_bound` is on, so this is reported, not an error). B4's rho is 0.997, close to the upper end of the 0.94 to 0.998 range the spec mentions.
3.10 **Environment.** Pinned versions run only in a venv inside the project folder; a venv in the Windows temp folder is blocked by an Application Control policy on numpy's DLLs. The system Python (numpy 2.4.6, pandas 3.0.3) also runs the suite and gives the same two failures.
3.11 **Two spec files.** `Docs/model_spec` (tracked, extensionless) and `Docs/model_spec.md` (untracked) disagree in detail; the project convention and `HANDOFF.md` name `Docs/model_spec.md`.

## 4. Remaining work, in order

1. Decide what Baseline 5 is (3.1). Either retrain it as the unconstrained cf-stability MLP per `baselines.toml` and keep the monotone networks as the main model's drift, or record a deviation in `Results/events_v4/deviations.md`.
2. Pull `origin/main` into the local copy (resolve the two untracked-file clashes), commit the missing scripts (`baselines_12.py`, a B5 replay and scoring script), and restore `Results/events_v4/summary.md`.
3. Settle one `Docs/model_spec.md` and freeze its open items (optimiser, rollout, seeds, weight decay as an explicit setting) before long runs.
4. Margin readout `m = 1/2 f_v^2 - f_dv f_v - f_s` with a unit test that reproduces the IDM targets -0.110 and +0.254; margin never in the loss.
5. Extend the monotone-MLP test to every controller model and to trained checkpoints.
6. Integrate AR(1): Kalman-likelihood fit on drift residuals (observation noise 0.02 m/s), then the noise-on replay and a 60 s rollout.
7. Train the main model, five seeds per type, with its own run record (config, seed, commit, history).
8. Pass 1 for the main model with `score_v2` and `pass1_v2` on v4, and report v3, v2 and registered alongside.
9. R4 and R5 once their definitions are written down; closed-loop error.
10. Slides.
11. HANDOFF for Person 3: checkpoints, seeds, config with weight decay explicit, the noise-off drift readout.
12. Investigate the two golden-hash test failures.

## 5. Update, session 2 (1 Dec 2026, branch `person2/baselines`)

Decisions applied: `Results/events_v4/summary.md` restored to its committed version; local `main` fast-forwarded to `origin/main` (`f2c6031`); the two untracked AR(1) files were backed up outside the repo (`%USERPROFILE%\Documents\phantomjam_local_backup\`) and origin's code kept. Docstring and comments were added on top in a comment-only commit (`1b0170d`, diff checked: only comment and docstring lines, 4 AR(1) tests pass from the repo root). `baselines_12.py` committed unchanged (`c1584c7`). Nothing was trained.

### 5.1 Baseline 5 status

**B5: not built to registered spec; retrain needed.** The registered Baseline 5 is an unconstrained cf-stability MLP, 3-64-64-1 tanh, one model per controller type, seed 0, settings in `Configs/baselines.toml`. What exists is a `MonotoneAccelerationMLP` 5-seed ensemble. No replay code for it is in git (only its outputs). The Pass 1 verdict file `baseline5_pass1_verdict.json` therefore describes the monotone ensemble, not Baseline 5. It must not be cited as Baseline 5.

### 5.2 Main model, early run

The existing monotone runs (`Results/models/baseline5_cf_stability_mlp/`, commit `de1cacc`, `train.py`, `training_data.py`) are relabelled **"main model, early run: deterministic monotone drift, MSE, no AR(1)"**. Spearman 0.832 (see 5.4). Not the final main model: no AR(1) noise, no Kalman objective, no 60 s rollout, no margin readout.

### 5.3 Colab route

Colab work runs as manual scripts: the script is written in the repo, the owner runs it in Colab, and outputs are saved to Google Drive. Reason: Windows Application Control blocks the colab-mcp launcher (and executables built in temp folders). `colab-mcp` stays registered but unused. No Windows security setting is changed.

### 5.4 Pass 1 recomputed (v4 pooled AstaZero test, 84 pairs, 21 events)

Code: `Src/phantomjam/score_baselines.py` (new, calls `score_v2`; 1000 resamples of whole events within vehicle x setting strata, seed 0, from `Configs/eval.toml`). Output: `Results/baselines_scores/pass1_v4_recomputed.csv`. D_hat files are the committed ones; `baselines_12.py` also re-ran (B1, B2) with no diff in tracked outputs.

| Predictor | Spearman | 95% interval | MAE (95% interval) |
| --- | --- | --- | --- |
| B1 type only | 0.611 | 0.531 to 0.674 | 0.264 (0.252 to 0.278) |
| B2 short gap | 0.443 | 0.316 to 0.567 | 0.208 (0.188 to 0.231) |
| B3 IDM | 0.697 | 0.584 to 0.796 | 0.111 (0.098 to 0.122) |
| B4 IDM + AR(1), mean of 20 seeds | 0.097 | -0.045 to 0.231 | 0.121 (0.105 to 0.137) |
| monotone drift ensemble (not registered B5) | 0.832 | 0.742 to 0.900 | 0.051 (0.045 to 0.058) |

Point estimates and MAE match the earlier reported values exactly. B1 to B4 intervals match exactly. For the monotone ensemble the interval differs slightly from the stored file (stored 0.749 to 0.903; recomputed 0.742 to 0.900). The recomputed one is stable under row order and split filtering; the cause of the stored one is not known (the code that produced it is not in the repo). The D_hat values themselves could not be regenerated (no replay code in git); the scoring starts from the committed D_hat.

### 5.5 Golden-hash tests (2 failing)

Both tests (`test_v1_and_v2_outputs_unchanged_byte_for_byte` in `test_events_v3.py`, `test_v1_v2_v3_unchanged_byte_for_byte` in `test_events_v4.py`) hash the output of the extraction code on one **synthetic scenario** (`scenario()`: five simulated cars, seeded noise, no real data). `canonical()` writes each output table with `DataFrame.to_csv(float_format="%.12g")` and feeds the text to SHA-256; GOLDEN_V1, V2 (events.py, events_v2.py) and V3 (events_v3.py) are the expected hashes.

Cause: **line endings, not data or library numerics.** On Windows `to_csv` returns text with `\r\n`, the goldens were made with `\n`. With `lineterminator="\n"` all three hashes (V1, V2, V3) match exactly, so the extracted tables are byte-identical in content with the pinned numpy 2.5.5, pandas 3.1.1, scipy 1.18.1. The tests were not edited. (Fix, for the owner of the tests: pass `lineterminator="\n"` in `canonical()`.)

### 5.6 Baseline 4 (IDM + AR(1)): fit and per-pair spread

Fitted by Kalman likelihood on training chunks (`ar1_parameters.json`; observation noise 0.02 m/s):

| Type | rho | sigma (m/s^2 per step) | stationary SD of xi = sigma / sqrt(1 - rho^2) |
| --- | --- | --- | --- |
| human | 0.9969 | 0.0529 | 0.67 m/s^2 |
| ACC-min | 0.9973 | 0.0611 | 0.84 m/s^2 |
| ACC-max | 0.9968 | 0.0338 | 0.42 m/s^2 |

Per test pair, mean and SD of D_hat over noise seeds 0 to 19: `Results/baselines_scores/b4_per_pair_seed_stats.csv` (also min, max and the B3 D_hat). Summary: SD across seeds per pair has median 0.15, mean 0.21, max 0.77 (human mean 0.29, ACC-min 0.19, ACC-max 0.12). The spread of the 20-seed means across pairs is SD 0.095, and the standard error of one 20-seed mean is about 0.034, so about a third of the between-pair variance of the B4 score is leftover sampling noise. Mean D_hat is 1.083 for B4 against 1.002 for B3.

Why B4 scores far below B3 (0.097 against 0.697), read from the files and `idm_ar1_replay.py`:
1. The residual is large and slow. With rho near 0.997 (correlation time about 33 s) the AR(1) state acts as a nearly constant acceleration offset of 0.4 to 0.8 m/s^2 over a 5 s to 80 s replay. The replay draws that state from the stationary distribution at the start of every pair, independently of the recorded situation.
2. That offset is larger than the drift differences B3 ranks on (B3 D_hat has SD 0.057 across pairs). The noise term, not the IDM, then sets how deep the simulated dip is.
3. Noise also biases D upward (deeper minimum), so the ranking of pairs is mixed with a random draw per pair. Individual seeds score only -0.01 to 0.36; averaging 20 seeds lifts it to 0.097, not to B3's level.
4. The fitted sigma and rho are estimated on IDM residuals, which contain IDM misfit (a systematic, slowly varying error), not only driver noise. That likely inflates rho and sigma. This last point is a reading, not tested here.

### 5.7 Known issues (added)

- The committed `Results/events_v4/summary.md` has an extra column in the ZalaZONE v2 row ("4 | 0"). The file is frozen, so this is noted, not edited.
- B5 scoring and replay code for the MLP is not in git (see 5.1, 5.4).
- `Docs/model_spec.md` (untracked, 4,929 bytes) was left untouched and uncommitted; it still disagrees with the tracked `Docs/model_spec` (3.11).
- Untracked and not committed: `Src/phantomjam/ar1_noise.py` (empty file), `test_monotone_mlp.py` (repo root), `Results/smoke_test/`.

## 6. Update, session 3 (1 Dec 2026, branch `person2/baselines`)

### 6.1 How D_hat is defined for noise-carrying models (verbatim quotes, task 2)

- `Docs/prereg.md:188` (7.4): "D̂ is deterministic for baselines 3 and 5 and for our model's drift (noise off). For baseline 4 it is the mean of D over noise seeds 0 to 19."
- `Docs/prereg.md:176`: Baseline 4, "20 noise seeds (0 to 19)".
- `Configs/baselines.toml:27-28`: `deterministic = ["baseline3_idm", "baseline5_cf_stability_mlp", "our_model"]   # our model: drift only, noise off`; `stochastic = { baseline4_idm_ar1 = "mean of D over noise seeds 0..19" }`. Also `:76-78`: `n_seeds = 20`, `seed_start = 0`, `dhat = "mean of D over the 20 noise seeds"`.
- `Docs/prereg_rationale.md:302`: "Deterministic for baselines 3 and 5 and our model's drift; mean over 20 noise seeds for baseline 4."
- `HANDOFF.md:299`: "Deterministic for 3, 5 and our drift; mean over seeds 0 to 19 for baseline 4."
- Reading: "mean over seeds" is a mean of per-seed D (the D of each noisy replay), not the D of a mean trajectory. This applies to Baseline 4 only. For the main model the registered D_hat is the drift-only replay, noise off.
- AR(1) state initialisation at replay start: **not covered** in the prereg, amendments, rationale, `baselines.toml` or `HANDOFF.md`. (The only start rule is "initial gap and speed are the recorded values", `baselines.toml:15`.) Our B4 code draws the state from the stationary distribution (section 5.6); that is a code choice, not a registered one.
- Noise seeds for the main model: **not covered** (it is replayed noise-off). Pass 2 uses "five training seeds (seeds 0 to 4)", `Docs/prereg.md:163`, which is training seeds, not noise seeds.
- R4, R5, closed-loop error: **not covered** anywhere in `Docs/`, `HANDOFF.md`, `Configs/` (searched for R4, R5, closed-loop, human vs ACC, headway order).
- Main model's training objective: `HANDOFF.md:312` only lists "the AR(1) noise head with observation noise 0.02 m/s, the likelihood, the integrator, the training data ..." as contents of `Docs/model_spec.md`, to be written. No objective is fixed in the prereg, amendments, rationale or config. Baseline 5's loss is fixed (`prereg.md:177`, `baselines.toml:105-108`): one-step acceleration MSE plus rollout loss, weight 1, 50 steps, 256 segments, warm-up 30.

### 6.2 Golden-hash helper (task 3)

`canonical()` in `Tests/test_events_v3.py` (v4 test imports it) now passes `lineterminator="\n"` to `to_csv`; nothing else changed. Full suite: **80 passed, 0 failed** (was 78 of 80). With the new `Tests/test_mlp_replay.py` (3 tests) the suite is 83 passed. Commit `86ad34f`.

### 6.3 `mlp_replay.py` (task 4)

`Src/phantomjam/mlp_replay.py` replays the recorded leader for any `mu(gap, dv, v)` checkpoint. It calls `idm_replay.replay_event_pair` (same windows, R2 rule, integrator, clipping); `idm_replay.simulate_pair` got an optional `accel_fn` argument, default unchanged (B3 D_hat recomputed on all 84 pairs: max abs difference 0.0 against the committed file).

Regenerated D_hat for the 15 monotone checkpoints and the 5-seed mean, against `baseline5_dhat_amendment3_test.csv` (84 pairs; `Results/baselines_scores/replay_check/monotone_replay_vs_committed.csv`):

| Column | max abs diff | mean abs diff |
| --- | --- | --- |
| D_hat_seed_0 | 1.5e-8 | 3.2e-9 |
| D_hat_seed_1 | 2.4e-8 | 6.9e-9 |
| D_hat_seed_2 | 1.0e-8 | 2.7e-9 |
| D_hat_seed_3 | 2.8e-8 | 4.4e-9 |
| D_hat_seed_4 | 1.5e-8 | 3.5e-9 |
| D_hat_ensemble (mean of per-seed D_hat) | 1.0e-8 | 2.0e-9 |
| nonpositive_gaps_seed_0 to 4 | 0 | 0 |

So the committed D_hat is reproducible from git at float32 precision. Rescored with `score_baselines.py` (`--only-extra`): committed and regenerated both give 0.832, interval 0.742 to 0.900 (MAE 0.051, 0.045 to 0.058).

**The interval gap is explained.** The stored file (`D_hat_ensemble_scores_amendment3_test.csv`, 0.7485 to 0.9030, MAE 0.0446 to 0.0577) is reproduced to all four endpoints by `score_v2` with **bootstrap seed 42**. `Configs/eval.toml` says seed 0, which gives 0.7419 to 0.8998. Seeds 1 and 2 give other values (`interval_seed_diagnosis.csv`). Row order, split filtering and the strata were ruled out. The stored interval used a non-registered seed; 0.742 to 0.900 is the registered one. Point estimate and MAE unaffected.

Unit tests: `Tests/test_mlp_replay.py` replays a known IDM through the generic path and matches `idm_replay` D_hat to 1e-12 (and the non-positive gap count); two more check a checkpoint round trip for both network classes.

### 6.4 Within-type Spearman (task 5, EXPLORATORY, not Pass 1)

`Src/phantomjam/within_type_exploratory.py` -> `Results/baselines_scores/within_type_exploratory.csv`. Point estimates only; per-type event counts are tiny (ACC-max 2 events, human 4, ACC-min 15), so no intervals. B1 skipped (constant within a type).

| Predictor | ACC-max (8 pairs, 2 events) | ACC-min (60, 15) | human (16, 4) | pooled (84, 21) |
| --- | --- | --- | --- | --- |
| B2 short gap | 0.786 | -0.034 | 0.306 | 0.443 |
| B3 IDM | 0.857 | 0.539 | 0.976 | 0.697 |
| B4 IDM + AR(1) | 0.643 | 0.281 | 0.747 | 0.097 |
| monotone ensemble | 0.952 | 0.683 | 0.888 | 0.832 |

### 6.5 Registered Baseline 5 training (task 6)

Implemented: `Src/phantomjam/unconstrained_mlp.py` (3-64-64-1 tanh, no constraints; raw `[gap, dv, v]` in, release convention `dv = v - v_lead` applied after standardisation), `Src/phantomjam/train_baseline5.py` (reuses `train.train_one_model` through a new optional `model_factory`, default unchanged; `training_data` unchanged; every setting read from `Configs/baselines.toml`; seed 0, one model per type; writes `{type}_seed_0.pt/.csv` and `run_record_{type}.json` with config, seed, git commit, history, runtime).

Timing: 1 epoch, human, CPU (8 torch threads): **20.6 s** (300 steps plus validation). Per-epoch cost is the same for every type (fixed batch and rollout size). The monotone runs stopped after 78, 91 and 32 epochs (201 in total, about 70 min); the worst case at 100 epochs each is about 105 min. Both exceed the 60 min limit, so **nothing was trained locally**. `Results/models/baseline5_registered/` does not exist yet.

Next: run `Jobs/colab/train_baseline5.py` in Colab (needs a `GITHUB_TOKEN` secret and `pairs.parquet` on Drive; takes the Drive path as its argument; outputs go to Drive). Copy the three `.pt` and `run_record_*.json` files into `Results/models/baseline5_registered/`, then run `mlp_replay` and `score_baselines --only-extra`. A GPU run may differ slightly from a CPU run; the run record names the device. The Colab script was syntax-checked only, not run.

### 6.6 Still open

- R4, R5, closed-loop error and the main model's objective and AR(1) start rule need written definitions (6.1).
- Stored B5 verdict file and interval used bootstrap seed 42; the registered seed-0 scores are in `pass1_v4_recomputed.csv`.
- Untracked and untouched: `Docs/model_spec.md`, `Src/phantomjam/ar1_noise.py` (empty), `test_monotone_mlp.py`, `Results/smoke_test/`. Stash `10eec88` left alone.

## 7. Update, session 4 (1 Dec 2026, branch `person2/baselines`)

### 7.1 Registered Baseline 5 launched (task 1)

Started on CPU as a detached hidden process (seed 0, all three types, settings from `Configs/baselines.toml`), from the repo root in PowerShell:

```
$env:PYTHONPATH = "<repo>\Src"
Start-Process .venv\Scripts\python.exe -ArgumentList "-u","-m","phantomjam.train_baseline5","--out","Results/models/baseline5_registered" -RedirectStandardOutput Results\models\baseline5_registered\train.log -RedirectStandardError Results\models\baseline5_registered\train.err.log -WindowStyle Hidden
```

`PYTHONPATH=Src` is needed because the venv has no editable install. Progress: `Get-Content Results\models\baseline5_registered\train.log -Tail 3` (one line per epoch). It writes `{type}_seed_0.pt/.csv` and `run_record_{type}.json` as each type ends; the `.log` files are git-ignored. Early epochs were slower than the 20 s timed in 6.5 because other jobs shared the CPU.

### 7.2 D2 check: does the early run match the spec? (task 2)

Evidence: `train.py`, `training_data.py`, `monotone_mlp.py` at `de1cacc` (since then only `train.py` changed, by an optional `model_factory` argument with unchanged default; `Configs/` unchanged since `de1cacc`), the 15 checkpoints and histories, and a rebuild of the datasets from the pair table.

| Spec requirement | Early run | Result |
| --- | --- | --- |
| Training split only | all gradient-training rows have base split `train`; train, validation and test row sets are disjoint for every type (0 overlap) | match |
| Normalisation from training data only | `input_mean` and `input_std` in all 15 checkpoints equal the statistics recomputed on the gradient-training rows (rtol 1e-6) | match |
| Seeds 0 to 4 | checkpoints for seeds 0 to 4, every type | match |
| Adam, lr 1e-3, batch 4096, 300 steps, patience 10, clip 10, weight decay 0, rollout 50 steps, 256 segments, weight 1 | read from `Configs/baselines.toml` by `train.py`; weight decay passed to Adam explicitly | match |
| float32 | state-dict dtype float32 | match |
| Early stopping on `2019-07-04_platoon8` | only for ACC-min. Platoon8 holds no human or ACC-max rows, so human early-stops on the last 15% of platoon3 and ACC-max on the last 15% of the training part of platoon4, 60 s buffer, both taken out of training | **mismatch with the old spec text; match with `Configs/baselines.toml`**. Spec section 2.2 corrected |
| Max 100 epochs | ACC-min seeds 1 and 3 ran all 100 epochs (best epochs 91 and 95); the other 13 stopped early | note: those two may not have fully converged |
| Device | checkpoints were saved from CUDA tensors; no run record names the device | note: a CPU rerun would differ at float precision |
| Run record (config, commit, versions) | none; only `.pt` (with history) and `.csv` | gap in documentation, not in training |

Row counts (train / validation / test): human 50,334 / 7,337 / 49,714; ACC-min 224,014 / 37,744 / 115,559; ACC-max 24,000 / 2,400 / 13,172. Reading: D2 holds with the early-stopping sets as registered for Baseline 5; the early run is the main model's drift.

### 7.3 Spec (task 3)

`git mv Docs/model_spec Docs/model_spec.md`; the untracked short draft is backed up at `%USERPROFILE%\Documents\phantomjam_local_backup\model_spec_untracked_draft.md`. Edits: section 2.2 (validation sets as registered); section 4 (two-stage objective, D1); section 5 (early run is the main model's drift, D2; new 5.1 Pass 1 seed-mean rule with the post-hoc disclosure, D3); section 6 (AR(1) fitted on drift residuals, R12 flag); section 8 (margin and peak-gain procedure, D4, IDM targets, C3 caveat); new section 13 "Changes from the design page". Status line still "Proposed". Commit `9e974f9`.

### 7.4 Monotonicity test, 15 checkpoints (task 4)

`Tests/test_monotone_checkpoints.py`: for each seed and type, autograd derivative signs on a 21 x 21 x 21 grid over that type's training range of (gap, dv, v) plus every training state; da/ds >= 0, da/ddv >= 0, da/dv <= 0 (tolerance 1e-12, double). 15 of 15 pass. Skipped when the pair table or checkpoints are absent.

### 7.5 `margin.py` (task 5)

`Src/phantomjam/margin.py`: margin, transfer gain, peak gain on 0 < w < sqrt(-2m); autograd derivatives for torch models, closed-form IDM; equilibrium root by Brent in the 5th to 95th percentile gap band; speed bins from `Configs/stats.toml` and `Results/stats/stats.json` (bins of at least 600 rows; v_e = mean speed of the type's rows in the bin). `Tests/test_margin.py` (6 tests): the IDM with v0 30, T 1.0, s0 2, b 1.5, delta 4 at gap 5.45 m and speed 3.454 m/s reproduces the derivative sets of Checks c3 and c5 (a = 1.0: m = -0.110, f_s 0.3666, f_v -0.3668, f_dv 0.5170; a = 2.5: m = +0.254), and gives peak gain 1.0392 at 0.316 rad/s with cut-off 0.468 rad/s. The IDM parameters were recovered from those derivative sets (`Checks/` does not state them); v0 barely matters. Autograd equals the closed form to 1e-9.

Full suite: **104 passed** (83 before, plus 6 margin tests and 15 checkpoint tests).

Early-run margin curves: `Results/main_model_early/margin_curves.csv` (170 rows). All with the C3 caveat (MSE training biases m toward stable, so the true m is probably more negative):

- ACC-min (15 bins): m < 0 in every seed from 4 to 32 m/s; 0 to 2 m/s is stable (m +0.015 to +0.027); 2 to 4 m/s is mixed (-0.011 to +0.010). From 4 to 32 m/s m ranges -0.032 to -0.139, deepest at 6 to 10 m/s (about -0.10 to -0.14); peak gains 1.05 to 1.9, highest at 18 to 22 m/s. Seeds agree on the sign except in the 2 to 4 bin.
- ACC-max (6 bins with an equilibrium, 14 to 26 m/s): m is -0.007 to -0.011 in every seed, peak gain about 1.13 to 1.15. Unstable, but only just. The 26 to 28 bin has no equilibrium in the band.
- Human (bins 12 to 26 m/s with an equilibrium): m is -0.001 to -0.004, close to marginal; from 22 m/s up it is -0.001 to 0.000, and at 24 to 26 m/s three seeds give m about 0 on the stable side. Equilibrium gaps are 29 to 68 m, at the top of the band, where f_s is of order 1e-4. No equilibrium in the band for 0 to 2 and 26 to 30 m/s (all seeds), and for some seeds at 12 to 14 and 24 to 26. Peak gains up to 1.16.
- No derivative sign constraint is active in any seed (smallest |f_s| 7e-5, |f_v| 6e-4, |f_dv| 0.10), but f_s for human and ACC-max is close to zero, so m there is small and sensitive.
- 30 of the 170 type-seed-bin entries have no equilibrium in the band (rows with s_e = "no equilibrium in band"); the other 140 have one.

### 7.6 Stage 2: AR(1) on drift residuals (task 6)

`Src/phantomjam/fit_ar1_drift.py`: setting as in `stochastic_ar1.py` (state latent speed and xi, speed observation noise 0.02 m/s, xi started in its stationary law). The drift is evaluated at recorded gap, dv and speed in double precision over training chunks only; no chunk was dropped. The Kalman covariance recursion does not depend on the data, so it is computed once per (rho, sigma) and shared by all chunks; the result is asserted equal to `stochastic_ar1.kalman_loglikelihood` before fitting. Optimiser, starts and bounds (rho 0.94 to 0.998) are those of `fit_ar1_kalman`. Output: `Results/main_model_early/ar1_parameters.csv` (15 rows).

| Type | rho (seed range) | sigma | stationary SD (m/s^2) | rho at bound | R12 |
| --- | --- | --- | --- | --- | --- |
| human | 0.9800 to 0.9801 | 0.0392 to 0.0393 | 0.197 to 0.198 | no | no |
| ACC-min | 0.9858 to 0.9862 | 0.0365 to 0.0369 | 0.220 to 0.222 | no | no |
| ACC-max | 0.9894 to 0.9896 | 0.0228 to 0.0230 | 0.158 to 0.160 | no | no (0.0005 under the 0.99 trigger) |

Baseline 4 (IDM residuals) had rho 0.997 and stationary SD 0.42 to 0.84; the monotone drift leaves a smaller and less persistent residual.

### 7.7 Still open

- Registered Baseline 5 run in progress; replay and Pass 1 follow when it ends.
- R4, R5, closed-loop error, the AR(1) start rule for a noise-on replay.
- `Results/models/baseline5_cf_stability_mlp/` still carries the Baseline 5 name; `baseline5_pass1_verdict.json` in it is wrong (bootstrap seed 42, ensemble) and must not be cited.
- `.gitignore` gained an allow rule for `Results/main_model_early/*.csv`.

## 8. Update, session 5 (1 Dec 2026, branch `person2/baselines`): one Colab job (written, not run)

### 8.1 What was written

Nothing was trained, replayed, scored or tested on the PC; new files were only syntax-checked (`py_compile`). Everything that computes runs in Colab inside `Jobs/colab/person2_job.py` (setup, cells and stages: `Jobs/colab/README.md`).

| File | What |
| --- | --- |
| `Jobs/colab/person2_job.py` | One Colab job, stages S0 to S8: setup, data check (13 raw files, 100,488,029 bytes; pair table rebuilt from raw must equal `pairs.parquet`), events v1 to v4 rebuilt (v4 must equal the frozen table; v1 to v3 summaries and counts must match), gates (pytest, B3 replay exact, 15 monotone checkpoints < 1e-6), registered B5 training (three types in parallel on one GPU), Pass 1 (v4 primary; v1 to v3 alongside), closed-loop error, R4 and R5, report and commit. Stage markers and `--resume` on Drive; `FAILED.md` and no commit on any failure; `--smoke` never commits. |
| `Jobs/colab/person2_stages.py` | The compute stages, each run in a fresh interpreter. |
| `Src/phantomjam/version_replay.py` | D_hat under each version's own measure function (`events.measure_event` for v1 and v2, `events_v3.measure_event_v3`, `events_v4.measure_event_v4`) on the simulated follower speed; no event module edited. |
| `Src/phantomjam/closed_loop.py` | Closed-loop error, vectorised over windows (EXPLORATORY). |
| `Src/phantomjam/exploratory_r45.py` | R4 and R5 (EXPLORATORY), with the proposed definitions word for word. |
| `Tests/test_version_replay.py`, `test_closed_loop.py`, `test_exploratory_r45.py` | 23 new tests: the recorded follower speed through `version_replay` reproduces the label D of every synthetic pair (v1 to v4) and, when the data is present, of every pair with a D in each real event table; the grid simulation equals `idm_replay` and `idm_ar1_replay` (same noise stream); window cutting, exact-model, collision, non-finite and bootstrap checks; median bootstrap and margin-ordering checks. |
| `Src/phantomjam/train_baseline5.py` | Run record also names the GPU, torch threads and `torch.version.cuda`. |
| `.gitignore` | Allow rules for the job's committed outputs (`Results/models/baseline5_registered/`, `Results/baselines_scores/`, `Results/closed_loop/`, `Results/exploratory/`). |
| `Jobs/colab/train_baseline5.py` | Deleted (superseded by S4). |

### 8.2 Readings fixed before any result

- v1 to v3 D_hat: the version's own window and depth rules run on the simulated speed, so the start level is the simulated mean over [window_start, t_fall). The committed v4 replays use the recorded `foll_start`; the v4 primary table keeps that, and the job reports v4 through `version_replay` as a diagnostic.
- v3: a simulated speed still falling at the cap keeps its lowest speed and is counted (the v4 rule in `Configs/baselines.toml`; HANDOFF left it open for v3; Configs not edited).
- B1 and B2 are refitted on each version's training labels for v1 to v3; B3, B4, registered B5 and the main model are not refitted.
- R5/R4 pair set: scored pairs with a measured D, all splits (dead band included); grows/dies-only set alongside. Closed-loop window: 600 samples (60.0 s) per window, non-overlapping, from the start of each test chunk; "completed" = every simulated state finite. All exploratory definitions are as proposed on 1 Dec 2026 and not agreed by the team.

### 8.3 Still open

- Run the smoke cell, then the full cell (`Jobs/colab/README.md`). The job appends its own summary below as 8.4.
- The untracked local `Results/models/baseline5_registered/` (partial CPU run of session 4: human finished, ACC-min stopped at epoch 8) must be moved aside before pulling the job's commit.

### 8.4 Colab run 20261130T220506Z (written by the job)

Full report: `Docs/colab_run_20261130T220506Z.md`. Clone HEAD `a172c33`, GPU NVIDIA L4, torch 2.14.1+cu130.

Gates: raw files and pair table pass; events v1 to v4 pass; pytest 127 passed (pass); B3 replay max diff 0.0; monotone checkpoints max diff 2.2e-08.

Registered B5 trained (seed 0): human 19 epochs (best 9); ACC-min 58 epochs (best 48); ACC-max 91 epochs (best 81).

Pass 1, v4 pooled test (84 pairs, 21 events):

| predictor | Spearman | 95% interval | MAE |
| --- | --- | --- | --- |
| B1 type only | 0.611 | 0.531 to 0.674 | 0.264 |
| B2 short gap | 0.443 | 0.316 to 0.567 | 0.208 |
| B3 IDM | 0.697 | 0.584 to 0.796 | 0.111 |
| B4 IDM + AR(1) (mean of D over noise seeds 0-19) | 0.097 | -0.045 to 0.231 | 0.121 |
| B5 registered (unconstrained cf-stability MLP, seed 0) | 0.863 | 0.812 to 0.907 | 0.041 |
| main model early (mean of 5 per-seed D_hat; primary, D3) | 0.832 | 0.742 to 0.900 | 0.051 |
| main model early, seed 0 | 0.840 | 0.758 to 0.905 | 0.051 |
| main model early, seed 1 | 0.827 | 0.738 to 0.895 | 0.052 |
| main model early, seed 2 | 0.830 | 0.737 to 0.899 | 0.052 |
| main model early, seed 3 | 0.824 | 0.738 to 0.894 | 0.052 |
| main model early, seed 4 | 0.843 | 0.758 to 0.908 | 0.051 |

Amendment 3 verdict: **not passed** (lower bound > 0: True; beats: {'B1': True, 'B2': True, 'B3': True, 'B4': True, 'B5reg': False}).

v1 to v3 scores (reported alongside), within-type, closed-loop error, R4 and R5 (exploratory): see the full report and `Results/baselines_scores/`, `Results/closed_loop/`, `Results/exploratory/`.
