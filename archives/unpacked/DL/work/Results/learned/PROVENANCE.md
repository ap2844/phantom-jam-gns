# Provenance of Pass 2 verdicts

## Invalid claim (preserved, not deleted)

- File: `Results/learned/pass2_pilot_unverified_claim.json`
- SHA-256: `F4DB75D01878456B0FA9B1F21B03198AF08143886E8BAA2F186ADADE531A6A7F`
- Source: working-tree `Results/learned/pass2.json` observed at session start
  (uncommitted modification of HEAD `4f48d75`).
- Content: `pass2: true`, `status: complete`, 95/95 "completed", 5/5 seeds
  successful at 5.0% and 7.0%.
- Why invalid:
  - The underlying runs are early-stopped pilots. Example
    `Results/runs/monotonic_corrected_eta5_seed0/history.json` has 11 epochs;
    `monotonic_corrected_eta3.5` has 57; `monotonic_zero` has 100. No fixed-budget
    run existed (`Results/runs_fixed_budget/` was absent).
  - HEAD `Results/learned/runs.json` had 59 entries with `budget_compliant: false`.
  - The working-tree `runs.json` has 95 entries but none carry `budget_compliant`.
  - `checkpoint_status.json` recorded `fixed_budget_complete: 0`.
  - `Docs/implementation_audit.md` requires all 95 audit runs to execute 100 actual
    epochs with patience disabled; the pilots do not.
- Action: bytes preserved verbatim; file renamed for clarity. It is comparison-only
  and must not be cited as a registered result.

## Authoritative verdict

- Source: `Results/runs_fixed_budget/` (equal-budget, 100 actual epochs).
- Aggregator: `phantomjam.fixed_budget.aggregate()`.
- Output: `Results/learned/fixed_budget/pass2.json` (and `Results/learned/pass2.json`
  after `finalize`).
- Rule: counts only runs with `fixed_budget == true` and
  `epochs_completed == epochs_requested` (100). Pass 2 requires corrected FSR > 0.5
  at one common registered level (3.5/5/7%) and plain FSR < 0.2 at 10%, in at
  least 3 matched seeds.

## Final registered verdict

- `registered_runs_expected`: 95
- `runs_completed`: 95
- `runs_rejected_noncompliant`: 0
- `n_equal_budget_completed`: 95
- `pass2`: true
- `status`: complete
- Successful seeds at 5.0%: 0,1,2,3,4 (5/5)
- Successful seeds at 7.0%: 0,1,2,3,4 (5/5)
- Successful seeds at 3.5%: none (0/5)
- Final-epoch sensitivity pass2: true
- Device: cpu
- Source: `Results/runs_fixed_budget/` (fixed budget, 100 actual epochs)

## Other preserved artifacts

- `Results/runs/` — 95 pilots + baselines 1-5 (never overwritten).
- `Results/runs/baseline5_cf_stability_mlp/best_pre_completion.pt` — not created
  (no combined checkpoint existed before completion; per-type checkpoints were the
  source). Baseline 5 now assembled from `human/`, `acc-min/`, `acc-max/` best.pt.
- `Results/diagnostics/ar1/`, `Results/diagnostics/optimization/` (pilot) — read-only.
- `Results/learned/runs.json` — pilot aggregate, preserved.
- `Results/learned/pass2_pilot_unverified_claim.json` — invalid claim, preserved.
