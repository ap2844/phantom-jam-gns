# Stage 1 plan — controlled single-factor ablations toward beating the cf-stability MLP

Planner/reviewer: Opus main session. Implementer: one Sonnet subagent at a time.
Read `STAGE0_PLAN.md`, `HANDOFF_STAGE0.md`, `work/Results/stage0/STAGE0_REPORT.md` first.
Status log for this stage: `HANDOFF_STAGE1.md` (append-only).

## Target to beat (SOTA-on-this-benchmark)
Unconstrained cf-stability MLP (Siddharth's verified reproduction, stored): pooled test Spearman
**0.879**, MAE **0.048**; ACC-min 0.828, human 0.941, ACC-max 0.714. Its predictions are on HPC
(blocker B1); we will ALSO reproduce it ourselves (config U-roll below ≈ same model class) so we have
paired per-pair predictions locally.

## Compute reality (verified 2026-11-30)
Ryzen 9 9950X 16C/32T, 61 GB RAM, RTX 5070 — but torch and scipy-compiled modules are blocked by
Windows Application Control. => **numpy-only training with hand-written backprop (incl. BPTT through
the rollout)**, parallel processes, 1 BLAS thread each. No downloads beyond what's installed.

## Protocol (pre-declared before any Stage-1 result is seen)
- Data/splits: frozen; per-controller train/val exactly as Subhi `training_data.py` (verified in
  Stage 0 to reproduce his stored normalisation and validation loss).
- Checkpoint selection: lowest validation total loss (acc MSE + w·rollout), patience as configured.
- **Model selection between configurations** uses DEVELOPMENT scores only: canonical replay D-Spearman
  / MAE on train+val events (166 pairs, 38 events; in-sample for acceleration but closed-loop D is not
  a training target) plus validation losses. Test (84 pairs) is evaluated for every configuration and
  ALL are reported (no cherry-picking); test has been seen historically, so any test claim is a
  "development-informed historical comparison" until external confirmation.
- Paired event bootstrap (Stage-0 `compare.py`, strict keys) for every config vs: Subhi monotone
  checkpoints, our U-roll reproduction, and the cf baseline when B1 is resolved.
- Every run writes: params `.npz`, history CSV, manifest JSON (config, seed, code SHA-256, data
  SHA-256, wall time, epochs, best epoch), replay predictions for train/val/test events.

## Stage 1a configurations (independent per-controller 3→64→64→1 tanh nets, 4,481 params each)
| ID | Weights | Objective | Budget | Seeds | Purpose |
|---|---|---|---|---|---|
| M-roll | softplus-positive (monotone) | acc + 0.5·rollout (Subhi) | 100 ep, pat 10, 300 steps/ep | 0–4 | replicate Subhi in numpy (gate: test pooled within seed spread of .843–.859) |
| U-roll | unconstrained | acc + 0.5·rollout | same | 0–4 | **the single factor**: remove sign constraint |
| U-acc | unconstrained | acc only | same | 0–4 | rollout objective effect |
| M-roll-200 | monotone | acc + 0.5·rollout | 200 ep, pat 20, ACC-min only | 0–4 | budget control (ACC-min selected at ep 74–95) |
= 15+15+15+5 = 50 network fits.

Init: monotone = effective weight U(0,1/fan_in), bias 0 (Subhi); unconstrained = torch nn.Linear
default (W,b ~ U(±1/sqrt(fan_in))). Adam lr 1e-3, batch 4096, 256 rollout segments of 81 samples,
30 warm-up + 50 scored transitions, grad-clip global norm 10, float32.

## Decision rules (pre-declared)
- If U-roll dev AND test ACC-min Spearman ≥ M-roll + 0.04 (mean over seeds) → monotone constraint is the
  bottleneck → Stage 2 builds on unconstrained nets (+ lag / history / soft-sign penalty variants).
- If U-roll ≈ M-roll → constraint is not it; examine cf-trainer details (rollout weight 1.0, global
  normalisation) and temporal state.
- U-acc vs U-roll decides whether rollout loss stays.

## Stage 1a outcome (2026-11-30) → see work/Results/stage1/STAGE1A_REPORT.md
Monotone constraint is the bottleneck; Stage 2 builds on unconstrained nets + rollout loss. Reference
model for all Stage-2 paired comparisons: **U-roll** (seeds and ensemble).

## Stage 2 decision rule (pre-declared BEFORE Stage-2 results, 2026-11-30)
A candidate "advances" iff, on DEV (150 pairs) and versus U-roll: ensemble pooled Spearman ≥ +0.02 with
paired CI lower bound > −0.01, ≥ 3/5 seeds with positive paired dev diff, dev MAE not worse by > 0.002,
and total non-positive-gap count over the 5 seeds (dev+test) not larger than U-roll's. Test numbers are
reported for every candidate but never used to choose. If none advances, U-roll stays the reference and
Stage 3 explores ensembles/regularisation/feasibility instead.

## Stage 2 candidates (only after 1a; chosen on dev scores)
A. Acceleration-lag: a_t = γ_c a_{t-1} + (1-γ_c) f(x_t), γ learned (1 param/controller), trained through rollout.
B. History-window MLP (last 3 s permissible history) and matched GRU (hidden 36).
C. Rollout horizon / weight sweep (w ∈ {0.5,1,2}, horizon 50 vs 100) on best Stage-1a model.
D. Seed ensembling (mean D̂) as a cheap variance reducer — secondary.
