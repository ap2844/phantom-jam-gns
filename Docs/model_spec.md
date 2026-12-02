# Phantom Jam GNS — Model Specification

**Project:** Phantom Traffic / Phantom Jam GNS  
**Role:** Person 2 — Model Development and Baselines  
**Primary Dataset:** AstaZero  
**Primary Analysis:** Pass 1 — Prediction

---

## 1. Objective

The objective is to learn the longitudinal acceleration behaviour of a vehicle from its current traffic state and use the learned dynamics to investigate whether a speed disturbance amplifies or attenuates as it propagates through following vehicles.

The model predicts the follower's acceleration. It does not directly predict the disturbance depth ratio, D.

Instead, the trained model is used to simulate the follower's motion while replaying the recorded trajectory of its direct leader. The simulated follower trajectory is then used to calculate a predicted depth ratio, D_hat, using the prescribed event-specific dip-measurement rules.

The primary evaluation investigates the relationship between predicted depth ratios and measured depth ratios.

## 2. Data and Experimental Protocol

### 2.1 Dataset

AstaZero is the primary dataset for model development and Pass 1 evaluation.

The additional datasets — UGA EV, CATS ACC and CARMA — are reserved for secondary analysis. They must not be pooled with AstaZero for the primary Pass 1 decision.

### 2.2 Fixed data split

The existing dataset, event definitions, labels and split assignments are fixed.

The primary split is `by_run_time_blocks`.

| Split | Assignment |
|---|---|
| Training | Remaining eligible training chunks |
| Validation (early stopping) | `2019-07-04_platoon8` for ACC-min. Platoon8 holds only ACC-min, so human and ACC-max use the last 15% in time of their own training data (human: `2019-07-04_platoon3`; ACC-max: the training part of `2019-07-04_platoon4`), with a 60 s buffer, as registered for Baseline 5 in `Configs/baselines.toml` |
| Testing | `2019-07-04_platoon10`, `2019-07-04_platoon9`, `2019-07-05_platoon1`, and the final 30% of `2019-07-04_platoon4` |
| Excluded | Chunks excluded by the prescribed time-block boundary and buffer rules |

The time-block split uses a 60-second buffer around the cut in the `platoon4` run.

The following rules are mandatory:

- Training updates must use training-split samples only.
- Validation data (platoon8 for ACC-min; the carved time blocks for human and ACC-max, taken out of training) may be used for early stopping and model selection, but not gradient updates.
- Test data must remain completely separate from training and model selection.
- Normalisation statistics must be calculated using training data only.
- Existing split files and configurations must not be modified.

The data loader must explicitly filter for `split == "train"` when preparing training batches.

### 2.3 Protocol compliance

The following are fixed by the preregistration and its amendments:

- Dataset and event definitions.
- Event thresholds and labels.
- Train, validation and test assignments.
- Primary scoring protocol.
- Pair-mode replay and depth-measurement rules.
- Baseline specifications.

Any necessary deviation must be documented rather than silently incorporated.

---

## 3. Drift Model

### 3.1 Model Inputs

The drift model is memoryless and predicts the follower's longitudinal acceleration using its current traffic state.

The model receives three input features:

| Feature | Definition | Description |
|---|---|---|
| Gap (s) | Distance between leader and follower | Inter-vehicle spacing (m) |
| Relative velocity (Δv) | v_leader − v_follower | Difference in vehicle speeds (m/s) |
| Follower velocity (v) | Current follower velocity | Follower's own speed (m/s) |

**Input representation:** `x = [s, Δv, v]`

The model uses only the current traffic state. Past acceleration values are not included as input features.

### 3.2 Controller-Specific Models

Three independent drift models will be trained:

1. Human-driven vehicles.
2. ACC-min vehicles.
3. ACC-max vehicles.

Each model is trained using only the training samples belonging to its corresponding controller type.

Controller type is handled through separate models rather than being supplied as an additional input feature.

### 3.3 Network Architecture

Each controller-specific model uses a two-hidden-layer multilayer perceptron (MLP).

| Layer | Configuration |
|---|---|
| Input | 3 features |
| Hidden layer 1 | 64 neurons, tanh activation |
| Hidden layer 2 | 64 neurons, tanh activation |
| Output | 1 neuron, linear activation |

**Architecture:** `3 → 64 → 64 → 1`

The architecture is based on the published cf-stability baseline architecture, with additional monotonicity constraints introduced for the proposed drift model.

### 3.4 Monotonicity Constraints

The model must satisfy the following physical sign constraints:

| Input variable | Required constraint | Interpretation |
|---|---|---|
| Gap (s) | ∂a/∂s ≥ 0 | Increasing the gap should not decrease acceleration |
| Follower velocity (v) | ∂a/∂v ≤ 0 | Increasing the follower's speed should not increase acceleration |
| Relative velocity (Δv) | ∂a/∂Δv ≥ 0 | Increasing relative velocity should not decrease acceleration |

To enforce these constraints, the input variables are transformed as follows:

`x' = [s, -v, Δv]`

The transformed inputs are standardised using training-only means and positive standard deviations.

All neural-network weight matrices are constrained to be non-negative. This is implemented using the Softplus transformation:

`W = softplus(Θ)`

Here, Θ represents unconstrained trainable parameters.

Biases remain unconstrained.

Since tanh is monotonically increasing and all weight matrices are non-negative, the network is monotonically non-decreasing with respect to each transformed input.

This guarantees the required derivative sign constraints.

The output layer uses a linear activation.

### 3.5 Numerical Integration

The learned acceleration is integrated using semi-implicit Euler integration.

**Time step:** `Δt = 0.1 seconds`

At each simulation step:

- Update velocity: `v_next = v_current + a × Δt`
- Update position: `x_next = x_current + v_next × Δt`

The same integration convention must be used consistently during training rollouts and evaluation replay.

---

## 4. Training Objective

The main model is fitted in two stages (decision D1, see section 13).

**Stage 1: drift.** The monotone drift is trained with a combination of one-step acceleration prediction loss and multi-step rollout loss, with no noise term. Sections 4.1, 4.2 and 5 describe this stage.

**Stage 2: noise.** The AR(1) parameters per controller type are fitted afterwards by Kalman likelihood on the stage-1 drift's residuals over training chunks only (section 6). The drift is not changed in stage 2. A joint Kalman-likelihood fit of drift and noise is not part of the main model; it is deferred to the paper as the R11 comparison.

### 4.1 One-Step Acceleration Loss

The one-step objective measures the difference between predicted and observed acceleration.

`L_acc = mean((a_predicted − a_observed)²)`

This encourages the model to reproduce the observed longitudinal acceleration behaviour.

### 4.2 Rollout Loss

The rollout objective evaluates whether the learned dynamics reproduce vehicle behaviour over multiple simulation steps.

The initial rollout configuration follows the published cf-stability setup:

| Parameter | Value |
|---|---:|
| Rollout horizon | 50 steps |
| Rollout segments | 256 |
| Rollout loss weight | 1 |

The combined training objective is:

`L_total = L_acc + L_rollout`

The implementation must document the state variables contributing to rollout loss and the procedure used to sample rollout segments.

Only training-split segments may contribute to gradient updates.

---

## 5. Optimisation and Training Configuration

The initial training configuration follows the published cf-stability settings where applicable.

| Parameter | Setting |
|---|---|
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 4096 |
| Maximum epochs | 100 |
| Steps per epoch | 300 |
| Early-stopping patience | 10 |
| Gradient clipping | 10 |
| Weight decay | 0 |
| Numeric precision | float32 |
| Random seeds | 5 (seeds 0 to 4) |

Early stopping and checkpoint selection must use validation data only (the sets named in 2.2).

**Early run is the main model's drift (D2).** The five-seed monotone runs in `Results/models/baseline5_cf_stability_mlp/` (code at commit `de1cacc`, filed under that name by mistake) were trained with the settings above, on the training split only, with early stopping on the sets in 2.2 and normalisation from training data only. They are the stage-1 drift of the main model and are not retrained. They are called "main model, early run". The registered Baseline 5 is a different network (unconstrained MLP), trained separately into `Results/models/baseline5_registered/`.

The model will be trained using five random seeds. Training histories, selected checkpoints, random seeds and final evaluation results must be recorded.

### 5.1 Pass 1 score for the main model (D3)

The primary Pass 1 score of the main model is the Spearman correlation between measured D and the **mean over the five seeds of the per-seed D_hat**, on the pooled v4 AstaZero test set (84 pairs, 21 events), with the event bootstrap of `Configs/eval.toml` (seed 0). The Spearman correlation of each single seed is reported alongside, so anyone can check that the ensemble rule did not inflate the result. D_hat is the drift-only replay with noise off (`Docs/prereg.md:188`, `Configs/baselines.toml:27`).

**Disclosure.** This rule was chosen after the early run's test score had been seen (ensemble 0.832 on the test set). It is a post-hoc choice, stated here and not hidden. The per-seed scores are the safeguard.

Weight decay must remain an explicit configuration setting. It must not be hidden in an optimiser default, since it will be treated as a separate factor during the subsequent noise audit.

---

## 6. AR(1) Noise Model

A separate AR(1) noise head will represent temporally correlated residual noise.

For controller type c, the noise process is:

`ε_t = ρ_c × ε_(t−1) + η_t`

where:

| Parameter | Meaning |
|---|---|
| ρ_c | Noise persistence parameter |
| η_t | Independent innovation noise |
| σ_c | Noise scale |

Noise parameters are estimated separately for each controller type.

The parameters are fitted using a Kalman likelihood approach.

The observation noise is fixed at:

| Observation | Noise level |
|---|---:|
| Gap | 0.02 m |
| Speed | 0.02 m/s |

A broad prior or permitted range for the persistence parameter should cover approximately 0.94–0.998.

The noise head is fitted separately from the deterministic drift prediction (stage 2, D1). For each seed and controller type, the residual is the recorded motion not explained by that seed's drift, evaluated at the recorded gap, speed and Δv over the training chunks only (the same chunks as stage 1). Its implementation must not alter the registered training data, split assignments or event labels.

The persistence ρ_c and innovation scale σ_c are reported per seed with the stationary SD σ_c / √(1 − ρ_c²), the log-likelihood, and whether ρ_c sits at a bound of its permitted range.

**R12 flag.** The fit is flagged R12 when the fitted ρ_c ≥ 0.99, or when a derivative sign constraint is active at an equilibrium (section 8). A ρ near 1 means the AR(1) state acts as a nearly constant acceleration offset and likely absorbs drift misfit rather than driver noise (as seen for Baseline 4, ρ ≈ 0.997).

The main model's Pass 1 replay does not use this noise (noise off). The AR(1) parameters feed the margin discussion and the noise audit (Person 3). The AR(1) start rule and noise seeds for any noise-on replay are not registered and must be stated wherever such a replay is run.

---

## 7. Pair-Mode Replay and Predicted Depth Ratio

The model must generate a predicted depth ratio for every required analysed event and follower pair.

For each pair:

1. Load the recorded direct-leader trajectory.
2. Initialise the follower using the prescribed initial state.
3. Replay the recorded leader trajectory.
4. Predict follower acceleration using the appropriate controller-specific drift model.
5. Integrate the simulated follower state using semi-implicit Euler integration.
6. Calculate the simulated follower's speed dip using the applicable event-specific dip rule.
7. Calculate the predicted depth ratio, D_hat.

The replay must follow the same prescribed start-level, search-window, cap and depth rules as the corresponding measured event definition.

### 7.1 Primary V4 Analysis

For the primary amended analysis, use the v4 dip rule specified in `HANDOFF.md` and `Configs/baselines.toml`.

The simulated follower speed must pass through the prescribed v4 dip-measurement procedure.

A simulated follower that is still falling at the end of the prescribed search window must follow the frozen v4 rule. It must not be silently discarded.

### 7.2 Predicted Depth Ratio

The predicted depth ratio is:

`D_hat = Simulated follower depth / Recorded direct-leader depth`

The replay function must be shared by all model-based predictors and baselines wherever applicable.

This ensures that differences in performance are not caused by inconsistent replay or depth calculations.

---

## 8. Stability-Margin Readout

The model will also provide a local stability-margin readout around equilibrium.

The margin is calculated as:

`m = 0.5 × f_v² − f_Δv × f_v − f_s`

where:

| Term | Meaning |
|---|---|
| f_v | Partial derivative of acceleration with respect to follower velocity |
| f_Δv | Partial derivative of acceleration with respect to relative velocity |
| f_s | Partial derivative of acceleration with respect to gap |

The derivatives are calculated using automatic differentiation (closed form for the IDM reference).

### 8.0 Procedure (D4)

For each controller type and each speed bin of `Configs/stats.toml` (width 2 m/s) with at least 600 rows (`min_rows_per_bin`; sparse bins are excluded):

1. Take the bin's 5th to 95th percentile gap band (`Configs/stats.toml` `[gap_band]`; values in `Results/stats/stats.json`).
2. Find the equilibrium gap s_e with μ(s_e, 0, v_e) = 0 inside that band, at the bin's mean speed v_e. If there is none, report "no equilibrium in band"; nothing is extrapolated.
3. Compute f_s, f_v, f_Δv by autograd at (s_e, 0, v_e) and the margin m.
4. Where m < 0, compute the peak gain of G(iω) = (f_Δv·iω + f_s) / (−ω² + (f_Δv − f_v)·iω + f_s) over 0 < ω < √(−2m), and the frequency at which it occurs.

The margin is reported per seed; the range across the five seeds is the band (a simplification of the bootstrap band of the design page). The R12 flag is raised if any derivative sign constraint is active (derivative within 1e-6 of zero) at an equilibrium.

Reference targets for the unit test (IDM, closed form): m = −0.110 (unstable, a_max 1.0) and m = +0.254 (stable, a_max 2.5); for the unstable case, peak gain 1.0392 at 0.316 rad/s, cut-off 0.468 rad/s.

**Caveat.** Stage 1 is trained with one-step MSE, so the fitted drift's margins are biased toward stable (synthetic check C3: an unstable IDM margin of −0.110 reads about −0.070 after MSE fitting). Every margin curve carries this caveat.

### 8.1 Interpretation

| Margin | Interpretation |
|---|---|
| m < 0 | Locally unstable; small disturbances are expected to grow |
| m > 0 | Locally stable; small disturbances are expected to decay |

The margin will be evaluated over relevant equilibrium speed bins and reported as a curve.

It is a separate diagnostic readout. It is not added to the training loss and does not replace the replay-based D_hat evaluation.

---

## 9. Baselines

All five baselines must be implemented according to `Configs/baselines.toml`.

Their registered specifications must not be changed.

The cf-stability baseline uses the following published configuration:

| Parameter | Setting |
|---|---|
| Architecture | 3 → 64 → 64 → 1 |
| Hidden activation | tanh |
| Models | One MLP per controller type |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 4096 |
| Maximum epochs | 100 |
| Steps per epoch | 300 |
| Early-stopping patience | 10 |
| Gradient clipping | 10 |
| Rollout loss weight | 1 |
| Rollout horizon | 50 steps |
| Rollout segments | 256 |
| Stability penalty | None |
| Weight decay | 0 |

The remaining four baselines must follow their exact definitions in `Configs/baselines.toml`.

Every model-based predictor must use the same pair-mode replay protocol when calculating predicted depth ratios.

---

## 10. Evaluation Protocol

The primary evaluation is performed on the unchanged AstaZero test set.

For every labelled test pair, the model must produce one predicted depth ratio, D_hat.

### 10.1 Primary Pass 1 Evaluation

The primary evaluation follows Amendments A3 and A7.

| Evaluation component | Requirement |
|---|---|
| Dataset | AstaZero |
| Test set | Registered `by_run_time_blocks` test split |
| Primary target | V4 amended depth ratio |
| Main metric | Spearman correlation between D_hat and D |
| Confidence interval | Whole-event bootstrap |
| Additional metric | Mean absolute error (MAE) |
| Baseline comparison | All five registered baselines |

The primary Pass 1 decision is based on the pooled AstaZero test set only.

### 10.2 Additional Reporting

The following analyses must also be reported:

- Primary v4 amended analysis.
- v3 amended analysis.
- v2 amended analysis.
- Registered v1 analysis.

AUROC is reported only when the prescribed small-controller-type rule is satisfied. If the test set does not meet that rule, AUROC must not be reported as a judged result.

The additional datasets are secondary analyses and must not be pooled with AstaZero for the primary Pass 1 decision.

---

## 11. Implementation and Verification Checks

The following checks must pass before full-scale training.

| No. | Check | Requirement |
|---:|---|---|
| 1 | Data loading | Only registered training samples used for gradient updates |
| 2 | Normalisation | Statistics calculated from training data only |
| 3 | Controller separation | Each model receives the correct controller-specific data |
| 4 | Monotonicity | All three derivative sign constraints verified using autograd |
| 5 | Output units | Predicted acceleration has the correct units |
| 6 | Integration | Semi-implicit Euler uses the prescribed time step |
| 7 | Replay | One D_hat generated for every required labelled pair |
| 8 | Dip measurement | V4 rules applied consistently |
| 9 | Data isolation | Test data never used for training or model selection |
| 10 | Stability margin | Numerical checks in `Checks/` pass |
| 11 | Training pipeline | Short training run and epoch timing completed |
| 12 | Reproducibility | Package versions, seeds, configuration and logs recorded |

The numerical stability-margin implementation must pass the reference checks provided in `Checks/`.

A short training run must be completed and one epoch timed before launching the full training job.

---

## 12. Reproducibility and Protocol Compliance

The following must remain unchanged throughout model development:

- Dataset and event definitions.
- Registered train, validation and test assignments.
- Event thresholds and labels.
- Primary scoring protocol.
- Pair-mode replay and depth-measurement rules.
- Registered baseline specifications.

Any deviation from these requirements must be recorded with its reason.

The following must be recorded for reproducibility:

- Model architecture and configuration.
- Optimiser and training settings.
- Random seeds.
- Input normalisation statistics.
- Noise-model parameters.
- Training histories.
- Selected checkpoints.
- Evaluation results.

No test-set prediction or result may be used to modify the frozen experimental protocol.

---

## 13. Changes from the design page

Design changes, recorded here. They are not pre-registration amendments (the pre-registration does not cover the main model's objective).

| No. | Design page | This specification | Reason |
|---|---|---|---|
| D1 | One joint Kalman-likelihood fit of drift and noise | Two stages: drift by one-step MSE plus rollout loss, then AR(1) by Kalman likelihood on the drift's training residuals | The drift fitted at zero noise is exactly the reference the audit arms are compared against, so Person 3 can reuse it. The joint fit becomes the R11 comparison in the paper |
| D3 | not stated | Pass 1 primary score uses the 5-seed mean D_hat; every seed also reported | Chosen after the early run's test score was seen (disclosed in 5.1) |
| D4 | Bootstrap band on the margin curve | Range across five seeds | Simplification |

**C3 caveat for D1.** MSE training pulls margins toward stable (check C3: −0.110 reads about −0.070). Each margin curve states this.

---

**Document status:** Proposed model specification. Implementation and training will begin only after the specification and its configuration have been checked against the frozen project protocol.
