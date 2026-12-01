# Hard monotonicity in the AstaZero rollout MLP

Removing the hard sign constraints improved finite-event amplification prediction for the archived Stage 1a implementation and events. The largest and most consistent gain was in ACC-min. Four historical test runs, repeated vehicles, and a bundled change in weight parameterization and initialization limit inference beyond these models and events.

## Matched comparison and chronology

Stage 1a had its own predeclared rule of at least +0.04 mean-over-seed ACC-min Spearman on development and historical test. The observed gains were +0.087 and +0.073, respectively. Stage 1a followed exposure to the historical test. The earlier registered Pass 1 remains a separate pooled baseline-comparison claim. The plan listed 166 development pairs, while the frozen outputs establish 150 eligible pairs across 38 events.

M-roll and U-roll trained separate 3→64→64→1 networks for human, ACC-min, and ACC-max using identical per-controller inputs and training splits, 4,481 parameters per network, the same normalization, Tanh hidden activations, and no vehicle identifier. Both used acceleration MSE and the same rollout objective over 80 transitions, with 30 warm-up and 50 scored transitions. Both used Adam at 0.001, 300 updates per epoch, batch size 4,096, 256 rollout segments per update, up to 100 epochs, patience 10, and lowest total validation loss for checkpoint selection. Both used seeds 0–4.

In M-roll, each effective weight matrix is the elementwise Softplus of its raw parameters. Since Tanh is increasing, compositions with nonnegative weights are nondecreasing in the three transformed inputs. Standard deviations are positive and normalized follower speed is negated. Thus the physical-coordinate partial derivatives satisfy fₛ ≥ 0, f_Δv ≥ 0, and fᵥ ≤ 0, with the other coordinates held fixed. U-roll uses the same input transform and Tanh activations with signed weights. M-roll starts with small positive effective weights and zero biases, while U-roll starts with signed fan-in-scaled weights and biases. The comparison estimates the effect of replacing this positive-weight implementation, including its initialization and optimization geometry. Equal widths leave effective capacity and optimization effects unresolved.

M-roll-200 increased both the maximum epochs and patience for ACC-min only. Four seeds selected the same ACC-min checkpoint, and the fifth improved validation loss slightly. The test ensemble Spearman moved from .856 to .854. The original ACC-min validation losses overlap, spanning .0787–.0796 for M-roll and .0779–.0839 for U-roll. U-acc holds the unconstrained network class fixed and drops rollout loss, changing the training and checkpoint objective together. Its test pooled ensemble Spearman was .839 versus .893 for U-roll, a paired difference of −.054 [−.096, −.022]. The Stage 5 soft sign variants already tested two penalty strengths. Their test ensemble Spearman values were .878 and .877, with development Spearman .830 for both. Their test gains relative to the hard implementation were therefore smaller numerically than U-roll's, and each soft variant scored below U-roll on this test.

Archive locators are `DL/STAGE1_PLAN.md`, `DL/work/Configs/stage1/ablation.toml`, `DL/work/Src/phantomjam/stage1/{nets.py,train.py,losses.py}`, and `DL/work/Results/{stage1/runs,stage5/summary.md}`. All 50 training manifests identify the same combined Stage 1 source SHA-256 `c93459fdf0a215d0c3a346efbafd5076f05cbe8a49fc25dae49885b69a3b60f0` and training-pair SHA-256 `c9cf076cbe37bd568fe83f813ee9ab45a29f1a5ab31e1b10d9b06071169fb44b`. The archived training data hash and eight individual source-file hashes matched the manifests.

## Amplification and replay feasibility

All values in the table use five-seed mean predictions. Differences are U-roll minus M-roll. Intervals are the archived paired, event-resampled 95% percentile intervals. These show sensitivity at the event level. The small number of runs and repeated vehicles constrain interpretation of the intervals.

| Frozen cohort | Pairs / events / runs | Spearman M → U | Δ Spearman [interval] | Amplification MAE M → U | Δ MAE [interval] |
|---|---:|---:|---:|---:|---:|
| Historical test, pooled | 84 / 21 / 4 | .856 → .893 | +.037 [.007, .070] | .0533 → .0398 | −.0134 [−.0176, −.0092] |
| Historical test, ACC-min | 60 / 15 / 2 | .739 → .810 | +.071 [.008, .147] | .0600 → .0413 | −.0187 [−.0247, −.0138] |
| Development, pooled | 150 / 38 / 7 | .780 → .831 | +.051 [.010, .104] | .0613 → .0529 | −.0084 [−.0134, −.0035] |
| Development, ACC-min | 128 / 32 / 5 | .710 → .800 | +.090 [.035, .171] | .0642 → .0543 | −.0099 [−.0151, −.0045] |

Omitting each historical test run in turn left pooled Spearman gains of +.029 to +.049. The two ACC-min runs separately gained +.091 for `2019-07-04_platoon9` (16 pairs) and +.097 for `2019-07-05_platoon1` (44 pairs). The human run gained +.038 and the eight-pair ACC-max run segment lost .095. On development, the pooled gain became −.021 after omitting the largest run, `2019-07-05_platoon2`. Exact resampling of the four test runs as a sensitivity check gave pooled percentiles of +.013 to +.080 for Spearman and −.0213 to −.0002 for MAE. This reshuffles the mix of controller types with the runs. The two ACC-min runs support within-run checks and offer limited evidence about new runs. Repeated vehicles and the prior exposure of the test also remain.

Two development rows were ineligible because the measured follower or direct-leader dip was truncated. For each of M-roll and U-roll, all 150 eligible development and all 84 eligible test pairs were finite and analyzed, with zero eligible simulation failures. The accuracy scores retained finite trajectories with a nonpositive gap. M-roll had no nonpositive gaps. U-roll had 0, 1, 0, 0, and 2 in seeds 0–4 on the 84 test pairs, across two unique pairs. Restricting both models to the 82 pairs without any seed's nonpositive-gap flag left +.0342 in pooled Spearman and −.0132 in MAE. U-acc had 5–14 flagged pairs per test seed. Test mean per-pair speed and gap RMSE were 0.469 m/s and 3.453 m for M-roll and 0.465 m/s and 3.410 m for U-roll. This yields an accuracy gain alongside occasional physical infeasibility in the unconstrained model.

Archive locators are `DL/work/Results/stage1/{STAGE1A_REPORT.md,paired_summary.csv,paired_bootstrap.json,predictions/}`, `DL/work/Data/processed/astazero/events_v4.parquet`, and `DL/work/Src/phantomjam/stage0/{compare.py,replay_np.py}`. Replay follows a recorded direct leader.

## Supported state derivatives

The accompanying script uses the archived checkpoints and measured ACC-min test states within replay windows. It samples about once per second and weights pairs equally for prevalence estimates. A state is in support when its 20th nearest ACC-min training-state distance in standardized input space is within a threshold calibrated at the 95th percentile using cross-run neighborhoods among the four ACC-min training runs. This retrospective definition screens for local empirical coverage, and its classifications depend on the chosen neighborhood and threshold. The three partial derivatives are calculated analytically at the measured states with the remaining coordinates fixed. The magnitude screen of 0.05 m/s² per training standard deviation is descriptive and uses the local gradient.

The support rule retained 4,586 of 4,636 sampled states, covering all 60 test pairs. M-roll had zero sign violations. Across U-roll seeds, pair-balanced prevalence was 20.7–38.1% for a positive follower-speed derivative, 0–0.5% for a negative gap derivative, and 0.8–1.5% for a negative relative-speed derivative. The positive follower-speed derivative passed the magnitude screen at 15.2–34.7% of supported states, with equal weight per pair. The 95th within-seed percentile of the physical follower-speed derivative ranged from +.026 to +.086 s⁻¹. 

The calculated gradients agreed with the archived network's backward pass at 100 sampled states for each of the ten ACC-min checkpoints. The derivatives characterize fitted acceleration laws. Vehicle aggregation, omitted state or memory, measurement noise, correlated inputs, and local coverage can influence fitted partial derivatives. The performance gain could arise from changes in derivative magnitudes, other aspects of the function class, or optimization. The saved contrast cannot identify a causal role for any one derivative.

## Benchmark context and stopping point

The matched hard-sign ablation supports the observed benchmark effect. To evaluate transfer, the consequential missing evidence is a preregistered matched comparison on additional independent runs and vehicle orders, with pooled Spearman primary and feasibility reported separately.

Stage 11 reports historical test Spearman of .879 for the supplied cf-stability reproduction, .893 for U-roll and .929 for V-ft. V-ft uses additional per-vehicle parameters. The order diagnostic has only three distinct platoon orders across ten runs, with BMW always at position 3. The vehicle effect and position effects are partly confounded. Archive locators are `DL/work/Results/stage11/STAGE11_REPORT.md` and `DL/work/Results/stage10/I3/position_check.json`.

To reproduce the new checks, extract `DL.zip` and run `py monotonicity_audit.py PATH_TO_EXTRACTED_DL` with NumPy, pandas, SciPy, and PyArrow installed. The script reads saved predictions and checkpoints and prints JSON.
