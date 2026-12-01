# OVERNIGHT PLAN — run all audit hypotheses with minimal tokens, maximal compute (2026-12-01)

Architecture (token-minimal):
1. ONE Sonnet build agent writes package `stage10` (all experiments as configs + one queue runner + an auto-summariser)
   and tests it on tiny settings. It launches nothing heavy.
2. A detached script `scripts/run_overnight.ps1` WAITS until previous work is complete
   (`work/Results/REPAIR_DONE.txt` and `work/Results/stage9/STAGE9_DONE.txt`), then runs the queue unattended:
   CPU queue (numpy engine, 14 workers) in priority order; failures are retried once with fewer workers; every step
   resumable. At the end the auto-summariser writes `work/Results/stage10/OVERNIGHT_SUMMARY.md` and marker
   `OVERNIGHT_DONE.txt`. No agent is involved while it runs.
3. The Opus planner wakes ONCE at the end, reads only OVERNIGHT_SUMMARY.md, verifies 1–2 numbers, decides.

Decision rules (pre-declared; applied mechanically by the summariser, reference = V-ft):
- Advance iff dev ensemble pooled Spearman ≥ ref + .01 with paired CI lo > −.01 AND (where CV exists) CV-dev ACC-min
  diff ≥ 0, MAE not worse by > .002, collisions (5 seeds, dev+test) ≤ ref. Test reported, never used to decide.

Queue (priority order; hypothesis IDs from AUDIT_PROMPT_results_and_hypotheses.md):
1. A3  V-ft-shrink λ∈{0.1,1,10} (L2 pull to parent) + CV
2. B2  V-ft-bound (scaled tanh output, bounds = train 0.1/99.9 % accel quantiles per type) + CV
3. A2  V-ft-leader, V-ft-pair (follower×leader); position check report
4. B1  U-roll-{softplus,silu} parents → V-ft-{softplus,silu} (tanh = existing)
5. D1/D3 noise audit on U-roll architecture at η=5 % of speed SD: plain / corrected / sham / partial α=.5, 5 seeds,
   fixed 100 epochs (no early stopping), selected + final checkpoints, derivative + margin readout on supported states
6. C1  AR(1) replay of V-ft (stationary σ, ρ from residuals), 100 draws: mean / median D̂, per-draw Spearman
7. E1  D noise ceiling (dip-rule sensitivity + OXTS-noise bootstrap through the frozen rule)
8. E3/D2 margin benchmarks (R4 ACC-min vs ACC-max, R5 human vs ACC) for U-roll, V-ft, M-roll, D1 arms
9. C2  V-ft-lik (AR(1) Gaussian likelihood training) — last (most expensive / riskiest)
Summariser also computes A4 (V-ft+V-emb ensemble), A5 (per-vehicle isotonic calibration fit on CV-dev) and E2
(within-(type×vehicle) Spearman) for every model.
