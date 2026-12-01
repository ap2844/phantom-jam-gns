# AUDIT PROMPT — Phantom-jam car-following on OpenACC AstaZero: verified results, open caveats, and candidate hypotheses

*Prepared 2026-12-01 by the Opus planning session for an independent auditor (human or AI). Paste this whole file as the
prompt. Every number below was produced by code in `C:\Users\Anvay 4\Downloads\DL\work` and re-checked by the planner
unless it is explicitly marked PENDING, STORED (not rerun) or HYPOTHESIS. Scope rule from the project owner: **AstaZero
only — no other dataset for training, pre-training, validation or confirmation.***

---

## 0. Your role as auditor

You are asked to (a) audit the evidence and reasoning below for errors, leakage, confounds and over-claiming, and (b)
rank, refine, reject or add hypotheses for the next experiments, with the aim of a defensible "beats the state of the art
on this benchmark" claim **and** a defensible mechanistic finding about training noise and string stability.
For each hypothesis you keep, state: the prediction, the cheapest decisive experiment, the pre-declared decision rule,
and the confounds it must control. Prefer falsifiable, cheap, paired experiments. Flag anything that would let test-set
information leak into model choice.

---

## 1. The task and the benchmark (frozen; do not change)

- Learn a car-following acceleration law a = f(s, Δv, v; controller), s = gap (m), Δv = v_leader − v (m/s), v = follower
  speed, Δt = 0.1 s, semi-implicit Euler (v ← max(v + Δt·a, 0); x ← x + Δt·v).
- Evaluation = **pair-mode replay**: each follower is simulated behind its own *recorded* direct leader over a frozen event
  window; the simulated speed trace gives a dip depth; **D̂ = simulated follower dip / recorded leader dip**, measured
  with the frozen rule R2 (events_v4, prereg amendment 3: start level = mean pre-fall speed; dip = minimum speed over the
  capped search window; truncation at the next leader slowdown).
- Ground truth D from the recording. Labels: grows D > 1.05, dies D < 0.95.
- **Primary metric: pooled Spearman(D̂, D)** on the frozen AstaZero test set — 21 events, 84 pairs (ACC-min 60 pairs/15
  events, human 16/4, ACC-max 8/2). Secondary: MAE |D̂ − D|. Feasibility: non-finite trajectories, trajectories with a
  non-positive gap (simulated collision). Uncertainty: paired event bootstrap (1000 resamples of whole events within
  vehicle × setting strata, strict key checks, failures never dropped).
- Data: OpenACC AstaZero (JRC), 10 platoon CSVs, 539,147 pair rows / 867 chunks; 59 events, 234 valid D
  (171 grow / 14 die / 49 undecided); test 63/7/14. Frozen counts reproduced exactly.
- Splits: by_run_time_blocks; per-controller validation (ACC-min = run platoon8; human = last 15 % of platoon3,
  ACC-max = last 15 % of platoon4, each with a 60 s buffer).
- "Development" (dev) = train + val events, 150 pairs / 38 events. **Note:** acceleration rows of these events are in
  the training data, but D itself is never a training target (except in the Stage-4 experiment, see §3.5).
- Important history: **the test set has been seen in earlier project phases**, so every test number here is a
  "development-informed historical comparison", not a pristine confirmation. Model *choices* in this phase were made on dev
  (and, where available, leave-one-run-out cross-validated dev, "CV-dev"), with rules declared before results.

---

## 2. Environment and engineering facts the auditor should know

- Windows Smart App Control blocks PyTorch and SciPy compiled modules on the workstation. All Stage 0–7 training used a
  **hand-written NumPy engine** (manual backprop incl. backprop-through-time over the rollout). Verification: float64
  finite-difference gradient checks (worst per-tensor rel. err ≤ 5e-6), reproduction of Subhi's stored PyTorch
  validation loss to 4.4e-6 rel., bit-identical determinism. A NumPy SciPy shim (savgol, trapezoid, rankdata) reproduces
  the HPC SciPy-built data to 1.1e-13 in acceleration.
- PENDING independent check: the same models retrained with PyTorch autograd (HPC jobs 18669/18670; local RTX 5070 via
  WSL, Stage 9). Until that agrees, a NumPy-engine bug remains a (small) live possibility.
- The verified cf-stability baseline predictions were copied read-only from Siddharth's HPC run; they reproduce its stored
  .8788/.0484 exactly, and the HPC data are content-identical to ours.

---

## 3. Results so far (chronological, verified unless marked)

### 3.1 Stage 0/0B — repository reconciliation and Subhi's checkpoints
- Subhi's 15 checkpoints labelled `baseline5_cf_stability_mlp` are **independent per-controller monotone (positive-weight,
  softplus-parameterised) MLPs** trained with acceleration MSE + rollout loss — *not* the cf-stability MLP. Relabelled
  `subhi_monotone_independent_rollout`. Test pooled Spearman .843–.859, MAE ≈ .053.
- AR(1) σ convention conflict: Subhi = innovation SD, Siddharth = stationary SD (stationary = innovation/√(1−ρ²)).
- Subhi's stored IDM D̂ used the recorded (not simulated) start level → .697 vs canonical .771.

### 3.2 Stage 1a — single-factor ablation (50 fits)
| Config | test pooled (5 seeds) | test ACC-min | test MAE |
|---|---|---|---|
| M-roll (monotone, numpy replication of Subhi) | .849–.865 | .72–.76 | .053 |
| **U-roll** (same, sign constraint removed) | .863–.892, ens .893 | .80–.82 | ens .040 |
| U-acc (unconstrained, no rollout loss) | .791–.858 | .77–.81 | .045–.053, **5–14 collisions/seed** |
| M-roll-200 (2× budget) | ≈ M-roll | | |
- **The positive-weight monotone constraint costs ≈ .08 ACC-min Spearman** (paired CI < 0 for every seed, on dev and test).
- The rollout loss is needed for physical feasibility.
- U-roll is a faithful reproduction of the cf-stability MLP model class; paired vs the verified cf baseline:
  +.014 [−.006, .029] (indistinguishable).

### 3.3 Stage 2 — temporal and rollout-objective variants (105 fits) — all negative
| Config | dev ens | test ens |
|---|---|---|
| U-roll (ref) | .831 | .893 |
| U-hist30 (3 s history MLP) | .834 | .873 |
| U-roll-h150 (150-step rollout) | .828 | .881 |
| U-roll-w2 (rollout weight 2) | .825 | .890 |
| U-lag (learned first-order acceleration lag, γ via rollout only) | .819 | .841 |
| U-hist10 | .813 | .846 |
| U-lag-teacher (lag teacher-forced on smoothed recorded a) | .795 | .723 (ACC-min .33–.55) |
| M-lag (monotone + lag) | .766 | .812 |
- None met the pre-declared advancement rule (dev ens ≥ U-roll + .02). **History and acceleration memory add no predictive
  information for D on AstaZero.** Teacher-forcing on Savitzky–Golay-smoothed acceleration is a shortcut and is harmful.

### 3.4 Stage 4 — differentiable amplification ("disturbance-fidelity") loss + LORO CV — negative
- Adds λ·mean(log D̂ − log D)² over TRAIN events (soft-min dip). Dev improves but is in-sample. Honest CV: ACC-min
  +.004 [−.027, .042]; test +.005 [−.020, .028]; **collisions rise 2 → 11**. Dropped.
- Cross-validation design note: ACC-min has 5 true run-level folds; human and ACC-max each live in a single run, so their
  "CV" is blocked leave-one-event-out within the run (weaker; one ACC-max fold has a flagged val-chunk overlap).

### 3.5 Stage 6 — vehicle-conditioned models (the current best)
AstaZero platoons are four commercial cars with different ACC firmware: Audi A6, BMW X5, Mercedes A-Class, Tesla Model 3.
Every vehicle appears in train, val and test of every controller type. Test mean D (ACC-min): Audi 1.105, BMW 1.254,
Mercedes 1.135, Tesla 1.116 (within-vehicle SD .04–.07). U-roll under-predicted BMW (1.172) and had within-vehicle
ACC-min Spearman only .63.

| Test (84 pairs) | **V-ft** ens | V-emb ens | V-roll ens | U-roll ens | cf-MLP (verified) |
|---|---|---|---|---|---|
| Spearman | **.929** | .921 | .766 | .893 | .879 |
| MAE | **.027** | .031 | .047 | .040 | .048 |
| collision trajectories | **1** | 6 | 5 | 2 | **16** |
| speed / gap RMSE | .39 / 2.8 m | — | — | .47 / 3.4 m | .57 / 10.7 m |

- V-ft = U-roll type net fine-tuned per (type × follower vehicle), ≤30 epochs, lr 3e-4, patience 5.
  V-emb = per-type net with a vehicle one-hot input. V-roll = 12 nets from scratch (overfits human: 4 train events/vehicle).
- **Paired vs verified cf-MLP (V-ft ens): +.050 [.022, .072] Spearman, −.022 [−.029, −.015] MAE**; ACC-min
  +.049 [.002, .091]; human −.018 [−.077, .143] (n.s.). Per seed: +.049, +.022, +.053, +.044, +.034 (CI > 0 for 3/5);
  MAE CI < 0 for all 5.
- Paired vs U-roll: test +.036 [.013, .059]; dev +.122 [.063, .197].
- PARTIAL CV (V-ft seed 0 only; other folds hit memory failures, being re-run): CV-dev ACC-min .884 vs U-roll .782,
  +.102 [.040, .199]; CV-dev human −.448 [−.584, .248] (tiny, weak CV) — **human is a concern to audit**.

### 3.6 Earlier project results (STORED, from Siddharth's repo; not rerun here)
- Primary shared-weight monotone MLP (4,739 params): zero-noise test Spearman .838–.850.
- **Pass 2 (noise audit) registered verdict TRUE**: with GNS-style target-corrected input noise, the false-stable rate
  exceeds 50 % at 5 % and 7 % of the speed SD in 5/5 seeds; plain noise stays below 20 % at 10 %. **Caveat:** at
  corrected 5 % seed 0, the selected checkpoint was epoch index 0, false-stable 98 %, 36/84 non-positive gaps, MAE .2365
  — i.e. the "stabilised" verdict coincides with a degraded/colliding simulator. No sham-correction control exists.
- Linear theory (C2): corrected noise inflates |f_v| and f_s → margin m = ½f_v² − f_Δv f_v − f_s pushed positive (stable);
  population result: f_corr − f_plain = −(α/Δt)·E[δv | x̃].
- IDM-AR(1) baseline: Spearman ≈ .09–.15 (stochastic replay randomises D̂).

### 3.7 Running / pending (do not treat as results)
Stage 5 (cf-GRU64, cf-LSTM64, cf-MLP + their Jacobian/stability penalty, soft-sign penalty MLPs); Stage 7 control
**U-ft / U-ft-x4** (identical fine-tuning without the vehicle split, ×1 and ×4 gradient steps); full V-ft/V-emb CV;
PyTorch re-implementation (HPC + local GPU); a pre-registered small causal-transformer falsification test (T-attn30).

---

## 4. Open caveats the auditor must weigh

1. **Test re-use.** The 84 test pairs were seen historically. Our selection used dev/CV, but the overall research path has
   looked at test many times (Stages 1–6 each reported test). Multiplicity across ~25 configurations is not corrected.
2. **Small groups.** ACC-max (8 test pairs, 2 events) and human (16 pairs, 4 events) make per-type CIs very wide;
   pooled Spearman is partly driven by between-type and between-vehicle mean shifts, not only within-group ranking.
3. **Vehicle confounds.** Is the vehicle effect really firmware, or (a) platoon position (if the order is fixed), (b) the
   *leader* vehicle's behaviour (the input), (c) vehicle-specific sensor/GPS noise in the gap/speed channels, (d) run-level
   effects? The four vehicles drove together, so per-vehicle effects are confounded with position/leader identity.
4. **Extra-training confound** for V-ft (U-ft control pending).
5. **Dev ≠ out-of-sample** for acceleration (dev events' rows are training rows); CV is weak for human/ACC-max.
6. **NumPy engine** not yet independently verified by autograd (pending).
7. **Feasibility**: collisions are counted but a finite trajectory with a collision still yields a numeric D̂.
8. **Pass 2 interpretability**: "corrected noise → stable" may be partly optimisation collapse (epoch-0 selection,
   collisions), not the covariance mechanism.

---

## 5. Hypotheses for the next round (ranked by planner's prior × value / cost)

Each item: **H**ypothesis — rationale from current evidence — **P**rediction — **T**est (cheapest decisive) —
**R**ule (pre-declare) — **C**onfounds.

### Group A — consolidating the SOTA claim (highest priority)

**A1. Controller identity (type × vehicle firmware) is the missing ingredient, not extra training.**
- Rationale: V-ft/V-emb both gain; V-roll from scratch overfits; BMW bias corrected.
- P: U-ft and U-ft-x4 stay ≈ U-roll (≤ +.01); V-ft − U-ft-x4 > 0 on CV-dev ACC-min and test.
- T: Stage 7 (running). R: paired CV-dev ACC-min CI lower bound > 0. C: gradient steps, seeds, selection rule.

**A2. The vehicle effect is follower firmware, not position or leader identity.**
- P: conditioning on *leader* vehicle instead of follower gives a smaller gain; conditioning on platoon position adds
  nothing once follower vehicle is known.
- T: V-ft-leader (fine-tune per leader vehicle), V-ft-pos (per position), V-ft-pair (follower × leader); check whether
  position ⟂ vehicle across the 10 runs (if order never changes, A2 is untestable — say so).
- R: dev/CV-dev ordering declared before running. C: data per slot shrinks with finer conditioning.

**A3. Partial pooling (hierarchical shrinkage) beats both pooled and per-vehicle nets where data are thin (human,
ACC-max).**
- Rationale: V-roll overfits; V-ft has a human CV concern.
- P: V-ft with an L2 pull toward the parent (penalty λ‖θ_v − θ_type‖²) or fewer fine-tune steps improves CV-dev human
  without losing ACC-min.
- T: λ ∈ {0.1, 1, 10} × 5 seeds (batched on GPU, minutes). R: CV-dev pooled ≥ V-ft + .01, ACC-min not worse by > .01.

**A4. Ensembling V-ft + V-emb (+ seeds) reduces variance.**
- P: small gain (+.005–.01) and fewer collisions than V-emb alone. T: mean-D̂ of existing predictions (free).
- R: chosen on CV-dev only.

**A5. Post-hoc per-vehicle calibration of D̂ (monotone/isotonic or affine, fit on dev) improves MAE without hurting rank.**
- P: MAE ↓, Spearman ≈. Caveat: affine shifts *between* vehicles can change pooled Spearman — fit on CV-dev only.

**A6. Recurrent/attention comparators do not beat V-ft (needed to claim SOTA against the full cf panel).**
- P: cf-GRU64/cf-LSTM64 ≈ U-roll or worse; T-attn30 ≤ U-hist30 (history is uninformative, Stage 2).
- T: Stage 5 (running), Stage 9 GPU. R: T-attn30 advances only if dev ens ≥ .973 (V-ft + .02).

### Group B — architecture and activation questions (the owner's "softplus after each hidden layer" idea)

**B1. Hidden activation (tanh vs softplus vs SiLU) matters little for an unconstrained net.**
- Rationale: with unconstrained weights the convexity problem disappears (a positive-weight + softplus network is
  convex in the sign-transformed input and cannot represent IDM's −K/s² curvature; that was a *monotone-constraint*
  issue, and Stage 1a shows the monotone constraint is exactly what costs .08). With free weights, tanh/softplus/SiLU MLPs
  are all universal approximators; differences come from optimisation and extrapolation.
- P: |Δ| ≤ .01 pooled. Softplus may extrapolate linearly (larger |a| far from data) → possibly more collisions; tanh
  saturates (bounded hidden units).
- T: 3 activations × V-ft pipeline × 5 seeds on GPU (batched). R: dev rule. C: match init scale (fan-in variance) so
  differences are not initialisation artefacts; log hidden saturation.

**B2. Bounded output a = c + r·tanh(g(x)) with physically justified bounds (e.g. −8…+4 m/s² from train quantiles) reduces
collisions without hurting fidelity.**
- Rationale: collisions come from extreme braking/acceleration out of support.
- P: non-positive gaps ↓; Spearman ≈. Note the derivative-scaling subtlety: stability margin terms scale differently
  under saturation (m = k²(½g_v² − g_Δv g_v) − k g_s), so the margin readout changes in either direction.
- T: V-ft-bounded, 5 seeds. R: collisions strictly fewer, Spearman not worse by > .005.

**B3. Soft sign penalty recovers physically signed derivatives (f_s ≥ 0, f_Δv ≥ 0, f_v ≤ 0) at little accuracy cost.**
- Rationale: the hard constraint hurts; a soft penalty could keep accuracy and make the margin readout interpretable
  (needed for R4/R5 margin benchmarks, where unconstrained nets reportedly misclassify human driving).
- T: Stage 5 U-roll-soft{0.1,1} (running) → then V-ft-soft. R: Spearman within .01 of V-ft and sign-violation rate on
  supported states < 5 %.

**B4. Expressive monotone constructions (mixed convex/concave activations, Runje & Shankaranarayana 2023) close most of
the monotone gap.**
- P: monotone-expressive ≥ M-roll + .05 ACC-min. Only worth it if B3 fails or a *guaranteed* sign constraint is required.

### Group C — the drift + AR(1) noise model (the original "GNS" design)

**C1. A deterministic drift trained by MSE is the right *predictor* of D; adding AR(1) noise at replay time hurts rank
prediction.**
- Rationale: IDM-AR(1) collapses to Spearman ≈ .1; stochastic replay randomises the dip of each event.
- P: V-ft + AR(1) replay (stationary σ, ρ fitted) gives lower Spearman per draw; the *mean* D̂ over many draws ≈ the
  deterministic D̂ only if the dip functional is near-linear (it is a minimum, so noise biases D̂ upward).
- T: replay V-ft with fitted AR(1) residual noise, 100 draws, report mean D̂, median D̂ and per-draw Spearman.
- Value: a clean, reportable explanation of why the stochastic baselines fail.

**C2. Training the drift with an AR(1)/Kalman likelihood instead of MSE changes the learned slopes (R11) and could improve
D prediction if MSE is biased by correlated residuals/measurement noise.**
- P (theory C3): MSE pulls an unstable margin about one-third toward zero relative to the likelihood fit.
- T: V-ft-lik (Gaussian AR(1) likelihood on acceleration residuals within contiguous chunks, ρ, σ per controller learned),
  5 seeds. R: dev/CV rule; also report fitted ρ (near-1 ρ = misspecification alarm, C4).
- C: identifiability of ρ vs drift on short chunks (R7).

**C3. Errors-in-variables: Savitzky–Golay-smoothed acceleration and noisy Δv/s inputs attenuate learned slopes.**
- T: train on a causal (one-sided) filter vs the centred SG target; also note the centred SG uses future samples →
  the task is retrospective reconstruction, not causal forecasting (document; do not change the frozen data).

### Group D — the noise-injection audit (the project's mechanistic contribution)

**D1. GNS-style target-corrected input noise pushes the learned margin toward "stable" via the covariance mechanism, not
only via optimisation collapse.**
- Rationale: stored Pass 2 is TRUE but confounded by collapsed checkpoints (epoch-0 selection, 36/84 collisions at 5 %).
- Design (pre-declare): on the strong architecture (U-roll and V-ft), at η = 5 % of speed SD: three arms — plain noise,
  corrected noise (target a − δv/Δt), **sham correction** (target a − δv′/Δt with δv′ independent of the input noise,
  same variance) — × 5 seeds, fixed budget, report selected AND final checkpoints, collision counts, and the learned
  derivatives (f_s, f_Δv, f_v) on common supported states.
- P: corrected − sham Jacobian shift follows −(α/Δt)·Cov(x̃)⁻¹Cov(x̃, δv) (|f_v| and f_s up); sham ≈ plain in
  expectation (population minimisers identical up to a constant), differing only by variance.
- Support for mechanism: corrected separates from sham in the predicted direction **in runs that remain healthy**
  (no collapse, collisions ≤ clean model + 2).
- Falsification: the shift disappears in healthy runs, or sham produces the same "stabilisation".

**D2. "False stable" from noise is partly an artefact of how stability is read (margin sign at equilibrium) vs how D is
measured (finite events).**
- T: for each arm, compare margin-based classification vs replayed D̂ classification on the same test pairs; report
  disagreement rates.

**D3. Partial correction α ∈ {0.25, 0.5} preserves rollout stability without the false-stable flip (the proposed fix).**
- T: add α arms to D1. R: rollouts finish & collisions ≤ clean + 2, false-stable rate ≤ plain + .1, Spearman within
  clean seed spread.

**D4. Does the same flip occur in cf-style unconstrained networks?** (The stored audit used the monotone architecture.)
If the flip only appears under the monotone constraint, the warning to practitioners is narrower.

### Group E — limits and measurement

**E1. Noise ceiling: D itself is measured with error; the achievable Spearman is < 1.**
- T: estimate D test–retest via (a) dip-rule sensitivity (R2 vs R0/v3 values available in events table),
  (b) bootstrap of the leader/follower speed noise (OXTS ≈ 2 cm/s) through the frozen dip rule. Report the implied
  attenuation ceiling for Spearman. If V-ft is near the ceiling, further architecture work is pointless.

**E2. Pooled Spearman rewards getting vehicle/type means right.** Report within-(type × vehicle) Spearman as a secondary
metric so that a claim cannot rest on mean shifts alone.

**E3. Margin benchmarks (R4: ACC-min < ACC-max stability; R5: human more stable than ACC)** on V-ft (with B3 if needed):
the cf-stability unconstrained nets reportedly read 79–92 % of human equilibria as unstable; separating human from ACC
would be a second, independent win.

---

## 6. What I (the planner) believe right now — for you to challenge

- The strongest current claim: **on AstaZero, controller-identity-conditioned fine-tuning (V-ft) beats the verified
  cf-stability MLP by +.050 [.022, .072] Spearman and −.022 MAE with far fewer collisions** — conditional on the U-ft
  control, full CV and the autograd re-implementation, which are running.
- The monotone constraint, temporal memory, longer rollouts, and an amplification-targeted loss do not help.
- Transformers/attention are unlikely to help (history is uninformative here; data are tiny); one pre-registered test runs.
- The softplus-activation idea matters mainly *inside* the monotone constraint (convexity); for free weights it is a
  low-prior, cheap test (B1).
- The noise-audit claim needs the sham control and healthy-run criterion (D1) before it can be published.

## 7. Deliverable requested from the auditor
1. A list of errors/leaks/confounds found in §1–§4, each with severity and a fix.
2. Your ranked hypothesis list (keep/modify/drop/add), each with prediction, test, decision rule, cost.
3. The minimal set of experiments that would make the SOTA claim and the noise-mechanism claim defensible to a
   skeptical reviewer, given **AstaZero only** and a historically seen test set.
