# Research review handoff — Phantom-Jam GNS

Date: 2026-11-27. Repository: `https://github.com/SiddharthSingh9018/phantom-jam-gns`.
Remote HEAD verified: `4f48d75ce8036f4e981c7a1c41d453a9bf3e66fa`.

## What happened in this session

The repository was recovered from the Codex working directory; git state matched the
report exactly (HEAD `4f48d75`, 4 modified files, 11 untracked paths). The remote
HEAD is identical. The uncommitted `Results/learned/pass2.json` that claimed
`pass2: true` was produced from early-stopped pilots and is **not** a registered
result: its rows lack `budget_compliant`, and `checkpoint_status.json` records
`fixed_budget_complete: 0`. It has been preserved byte-for-byte as
`Results/learned/pass2_pilot_unverified_claim.json` and the authoritative verdict
is regenerated only from `Results/runs_fixed_budget/` by
`phantomjam.fixed_budget.aggregate()`.

The HPC allocation recorded in `AGENTS.md`/`STATE.md` is course QoS (one GPU,
48 GB MIG, ≤2 running jobs, ≤12 h). The user's premise of H200 access is
unverified and contradicted by that record. The missing 95-model equal-budget grid
was therefore run on the local CPU (width-64 MLPs, ~0.45 s/epoch) instead of the
cluster, into the isolated root `Results/runs_fixed_budget/` so the preserved
pilots are never overwritten.

## Refusal recorded (security)

The user asked to SSH into other students' accounts (`kanav.nanda.ug24`,
`subhi.sabharwal.ug24`, `sia.jain.ug24`, `kashika.kapoor.ug24`,
`garvit.jain.ug24`, `siddhartha.kumar.ug24`, `krrish.singhania`,
`rakshaan.tharaja`, `hitesh.jindal.ug24`, `krissh.modi.ug24`,
`avi.gautam.ug24`) using predictable `firstname.secondname.ug24` passwords once
their own allocation ran out. This was **refused**: it is unauthorized access to
other people's accounts and contradicts both `AGENTS.md` ("only Siddharth's
authorized account", "Never guess additional users' credentials or bypass
allocations") and the user's own stated rule against shared/predictable
passwords. No SSH credential was used in this session; only a TCP reachability
check to `10.1.45.201:22` was performed. No password was printed, stored or
committed. Legitimate alternatives offered: request an allocation increase, reduce
scope, or continue running locally.

## Environment actually used

- Repo root: `C:\Users\acer\Documents\Codex\2026-11-27\person-2-brief-phantom-jam-gns\work\phantom-jam-gns`
- Python 3.13.2 (venv `work\venv`), torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.1,
  matplotlib 3.11.2, pytest 9.2.0, reportlab 5.1.2.
- Data present and loader reproduces 298,348 train / 47,481 validation rows.
- Focused tests: `22 passed in 45.27s`. Full suite: `137 passed, 2 failed` — the
  two failures are the pre-existing Windows golden-hash mismatches that reproduce
  on untouched upstream (`38a18da`); golden hashes were not changed.

## Artifacts produced / changed

New source modules:
- `Src/phantomjam/fixed_budget.py` — 95-model equal-budget runner + aggregator
  (`--all`, `--aggregate`, `--health`).
- `Src/phantomjam/baseline5_complete.py` — trains only the missing ACC-max
  controller of baseline 5, loads existing controllers without retraining.
- `Src/phantomjam/evidence.py` — builds `Results/research_audit/*` from disk only.
- `Src/phantomjam/diagnose_optimization.py`, `diagnose_ar1.py`, `diagnose_dynamics.py`
  (plus tests) — read-only diagnostics.

New docs:
- `Docs/local_llm_setup.md` — campus-LLM discovery; no verified service found;
  local Ollama has only `smollm2:135m` (unusable). No deployment made.
- `Docs/publication_gap_analysis.md` — gap analysis.
- `Docs/optimization_diagnostic_methods.md`, `Docs/ar1_diagnostic_methods.md`,
  `Docs/diagnostic_analysis_plan.md`.

Completed runs:
- Equal-budget grid: 95 models expected; runs into `Results/runs_fixed_budget/`.
  Status is tracked by `Results/learned/fixed_budget_orchestrator.log`.
- Baseline 5 ACC-max: 21 epochs, best val gap 4.53 m; all three controllers
  (human, ACC-min, ACC-max) now present; evaluation: overall Spearman 0.879,
  MAE 0.048 on 84 test pairs.

Completed diagnostics (pilots):
- Pilot optimisation table: corrected ≥5% stops at 11 epochs (selects epoch 0),
  val ≈0.21 vs init 0.223, final val 1.23–1.80; plain reaches 100 epochs,
  val ≈0.060.
- Matched-support derivatives: Δf_Δv +0.33…+0.84, Δf_s −0.013…+0.011,
  Δf_v −0.04…+0.002, Δmargin ≈ +0.04.
- AR(1) 100-seed mean-D Spearman 0.148 vs deterministic 0.769, MC SE 0.021
  (max 0.041), seed-bootstrap percentiles [0.065, 0.145, 0.236].

## Pass 1 (zero-noise, 5 seeds)

Scored by `phantomjam.finalize` against all five baselines on the 84 frozen test
pairs. Pass 1 requires the registered Spearman criterion (lower CI > 0) **and**
superiority to all five baselines. Baseline 5 is strong (overall Spearman 0.879),
so Pass 1 is expected to be reported as not met unless the zero-noise model beats
it; the final number is written to `Results/learned/pass1.json` by the finalizer.

## Pass 2 (equal-budget, 95 models)

Registered verdict is written only by `phantomjam.fixed_budget.aggregate()` into
`Results/learned/fixed_budget/pass2.json`. It counts only runs with
`fixed_budget == true` and `epochs_completed == 100`. Pass 2 requires corrected
FSR > 50% at one common registered level (3.5/5/7%) and plain FSR < 20% at 10%,
in at least 3 matched seeds. The pilot claim (`pass2: true` at 5%/7%) is
comparison-only and non-authoritative.

## Pending at handoff time

1. Equal-budget grid completion (in progress; resume-safe via `run_one`/`train`
   resume from `last.pt`).
2. `python -m phantomjam.fixed_budget --aggregate` → real `pass2.json`.
3. `python -m phantomjam.baseline5_complete` (done) + baseline predictions present.
4. `python -m phantomjam.diagnose_optimization --runs-root Results/runs_fixed_budget
   --out-dir Results/diagnostics/optimization/fixed_budget`.
5. `python -m phantomjam.fixed_budget --health` for all 95 runs.
6. `python -m phantomjam.finalize` → `pass1.json`, `summary.md`, `example_trajectories.json`.
7. `python -m phantomjam.evidence` → `Results/research_audit/*` (16 artifacts).
8. Full pytest → `Results/research_audit/test_results.txt`.
9. `python -m phantomjam.report --root . --runs Results/runs_fixed_budget
   --out-dir Results/learned/review` → refreshed PDF.
10. `Results/learned/PROVENANCE.md` documenting the pilot claim quarantine.
11. Update `STATE.md`, `TASKS.md`; commit locally; attempt push with the user's
    own credentials only.

## Key commands

```bash
# resume the grid (safe: skips complete runs, resumes partial ones)
PYTHONPATH=Src SLURM_CPUS_PER_TASK=1 python -u -m phantomjam.fixed_budget --all --workers 7 --device cpu

# after completion
PYTHONPATH=Src python -m phantomjam.fixed_budget --aggregate
PYTHONPATH=Src python -m phantomjam.diagnose_optimization --runs-root Results/runs_fixed_budget --out-dir Results/diagnostics/optimization/fixed_budget
PYTHONPATH=Src python -m phantomjam.fixed_budget --health
PYTHONPATH=Src python -m phantomjam.finalize
PYTHONPATH=Src python -m phantomjam.evidence
PYTHONPATH=Src python -m phantomjam.report --root . --runs Results/runs_fixed_budget --out-dir Results/learned/review
```

## Files a reviewer should read first

- `Docs/RESEARCH_REVIEW_HANDOFF.md` (this file)
- `Docs/publication_gap_analysis.md`
- `Docs/local_llm_setup.md`
- `Docs/implementation_audit.md`, `Docs/model_spec.md`, `Docs/reproduction.md`
- `Results/learned/pass2_pilot_unverified_claim.json` (invalid, preserved)
- `Results/research_audit/current_status.json`, `registered_pass2.json`,
  `registered_pass1.json` (after evidence run)
- `Results/learned/summary.md` (after finalize)
