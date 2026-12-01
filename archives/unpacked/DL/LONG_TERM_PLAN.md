# Long-term plan — beating SOTA on disturbance-amplification prediction (OpenACC AstaZero)

> **SCOPE RULE (user, 2026-12-01): AstaZero ONLY.** No other dataset is used for training, pre-training,
> validation or confirmation. Items below that mention UGA EV, CARMA, other OpenACC campaigns or
> "external confirmation" (Phase C6, D3, §0.3 external part) are CANCELLED. Robustness comes from
> leave-one-run-out CV within AstaZero only. Nothing outside AstaZero has ever been downloaded or used.

Author: Opus main session, 2026-11-30. Supersedes nothing frozen; complements STAGE1_PLAN.md.
Inputs: project design page ("Phantom-Jam GNS on Real Data", Downloads), Stage 0/1a reports, running Stage 2.

## 0. What "beat SOTA" must mean here (so the claim survives review)
Benchmark 1 (ours, pre-registered): per-pair D̂ vs measured D, pooled Spearman on frozen v4 AstaZero
test (84 pairs, 21 events), MAE, feasibility. The design page fixes the comparator panel:
cf-stability **MLP, GRU, LSTM, ± stability (Jacobian) penalty**, cf-uncertainty **IDM+AR(1)**, a
**KIDL-style stability-penalised MLP**, calibrated IDM, type and short-gap rules. A SOTA claim requires:
1. Best model chosen on development data only (pre-declared rules), evaluated once per stage on test.
2. Paired event-bootstrap ΔSpearman CI > 0 vs **every** strong comparator re-run on our splits
   (at minimum our faithful cf-MLP reproduction U-roll, cf-GRU, cf-LSTM); MAE non-inferior (≤ +0.003);
   no more non-positive-gap / non-finite failures than the comparator.
3. Confirmation beyond the historically-seen test: leave-one-run-out cross-validation on AstaZero and,
   if obtainable, an external campaign (UGA EV / other OpenACC campaigns) — downloads need user OK.
Secondary wins that strengthen the story (design page R4/R5, Benchmark 2):
- R5: learned margin ranks human more stable than ACC (unconstrained nets reportedly fail this).
- R4: margin rises with ACC headway (min < max).
- Benchmark 2: trajectory speed/gap RMSE within a small margin of the best network.

## 1. Where we are (verified)
- U-roll (unconstrained independent MLP, acc + rollout loss) = faithful cf-MLP reproduction:
  test ens .893/.040 (seeds .863–.892). Monotone constraint costs ≈ .08 ACC-min Spearman.
- Remaining error is concentrated in ACC-min (60/84 pairs, Spearman ≈ .81).
- Seed variance non-trivial (pooled .863–.892) ⇒ ensembling is a cheap, legitimate gain.

## 2. Phases

### Phase A — Stage 2 (running): temporal & rollout-objective variants on U-roll
U-lag (u-mode), M-lag, U-lag-teacher, U-hist10, U-hist30, U-roll-w2, U-roll-h150. Decide with the
pre-declared Stage-2 rule (STAGE1_PLAN.md). Outcome sets whether GRU/LSTM get compute as *candidates*
(they get it anyway as *comparators* in Phase B).

### Phase B — Comparator panel (required for any SOTA statement)
Implement in the numpy engine, trained on identical splits/data, 5 seeds × 3 controllers each:
- cf-GRU: 1 layer, hidden 64, 30-sample window, linear head (13,313 params) — window-reset semantics as in
  cf-stability (`forward` restarts over the supplied window each step), acc + rollout loss.
- cf-LSTM: 1 layer, hidden 64, same window (17,729 params).
- cf-MLP + Jacobian/stability penalty (cf "E5" control) and a KIDL-style string-stability penalty MLP.
- Canonical IDM and IDM+AR(1) with stationary σ (already have IDM params via Subhi; refit per controller
  on train split with the canonical simulator to remove the calibration/replay mismatch).
Paired bootstrap of every candidate vs every comparator. Cost: GRU/LSTM BPTT in numpy is slow
(~100 s/epoch under load) → optimise kernels first (fused gates, preallocation, float32) or reduce
steps/epoch only for comparators with a documented, equal-budget rule.

### Phase C — Methods that can actually move the metric (candidates, dev-selected)
C1. **Disturbance-fidelity loss** (design page item "add amplification to the rollout loss"): during
    training, replay TRAIN-split events (leader recorded, follower simulated, full event windows), compute
    a differentiable dip depth (soft-min over the capped search window with temperature τ, start level from
    the recorded pre-fall mean) and add λ·|log D̂ − log D| over train events with valid D. Uses only training
    labels; directly aligns training with the scored quantity. Requires CV dev (Phase D) because train-event
    D becomes a training target.
C2. **Seed / snapshot ensembles** (mean D̂ of k members) — report as its own model, chosen on dev.
C3. **Soft sign penalty** instead of hard monotonicity: λ_s·mean(relu(−f_s)+relu(−f_Δv)+relu(f_v)) on
    supported states. Goal: keep U-roll accuracy while restoring physical signs → enables honest margin
    readout (R4/R5) — a two-benchmark win the unconstrained cf MLP cannot claim.
C4. Whatever Phase A supports (lag / history / longer horizon / heavier rollout weight).
C5. Gap-barrier (collision-only) penalty if non-positive gaps persist in the selected model.
C6. Multi-campaign pre-training (other OpenACC campaigns, ACC only, never pooling CACC) then AstaZero
    fine-tuning — only with user approval for downloads; evaluate as transfer, AstaZero test unchanged.

### Phase D — Honest model selection and confirmation
D1. Leave-one-run-out (by AstaZero platoon file, respecting controller coverage) cross-validated dev
    score: train on all-but-one run's train rows, score D on the held-out run's events. Gives an
    out-of-sample dev estimate (needed once C1 trains on train-event D). Expensive (~10 folds) but CPU-cheap
    per fold for MLPs; run only for finalists.
D2. Final locked comparison: freeze the chosen config + comparator configs in a manifest; run 5 fresh
    seeds of everything; evaluate once on test; paired CIs; multiplicity: Holm across the pre-listed
    comparator family.
D3. External: UGA EV / CARMA secondary events (frozen v4 extraction exists for UGA: 39 pairs) — needs data.

### Phase E — Secondary benchmarks & write-up
Margin curves per controller with bootstrap bands (R4/R5), trajectory RMSE table (Benchmark 2),
Pass-2 noise audit replicated on the final unconstrained architecture (corrected vs plain vs sham),
final report + reproducibility bundle.

## 3. Execution order & compute (16 workers, ~1.6 MLP-epochs/s aggregate)
1. Phase A finish + decision (running).
2. Phase C2 (ensemble, free) and C1 implementation + D1 CV harness (subagent) in parallel with
   Phase B comparator implementation/optimisation (separate subagent after C1, never two writers on
   the same files).
3. Run Phase B comparators + C1/C3 candidates (≈ 150–250 fits).
4. D1 CV for top-3 + best comparator; D2 locked run; E.

## 4. Kill criteria
- If C1 fails to beat U-roll on CV dev, drop it; report.
- If no candidate beats U-roll with CI > 0 on CV dev, the SOTA claim becomes "reproduction matches cf-MLP;
  sign-constraint diagnosis; soft-sign model wins the margin benchmarks (if C3 succeeds)" — still a result.
