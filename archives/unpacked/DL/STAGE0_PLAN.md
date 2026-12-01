# Stage 0 / 0B plan — reconcile repos, evaluate Subhi's checkpoints

Owner: main session (Opus) plans/reviews; one Sonnet subagent implements. Date: 2026-11-30.
This file is the single source of truth for the work. If a session/account limit hits, the next
agent reads this file, then `HANDOFF_STAGE0.md` (status log), then continues.

## 0. Layout (all under `C:\Users\Anvay 4\Downloads\DL`)

| Path | Role | Write? |
|---|---|---|
| `src_sidold/phantom-jam-gns-sidold-main/` | Siddharth repo (has STATE.md/TASKS.md/AGENTS.md; replay.py, assess.py, evaluate.py, learn_data.py, fixed-budget results) — pristine extract | **NEVER** |
| `src_main/phantom-jam-gns-main/` | Subhi repo (monotone_mlp.py, train.py, training_data.py, idm*.py; `Results/models/*` with 15 `.pt` checkpoints + baseline3/4 per-pair D_hat) — pristine extract | **NEVER** |
| `work/` | Working copy of Siddharth repo + `Data/raw/astazero` (downloaded from JRC) | only `work/Data/`, `work/Src/phantomjam/stage0/` (new package), `work/Tests/test_stage0_*.py`, `work/Results/stage0/` |
| `.venv/` | venv with `--system-site-packages` (numpy 2.5, pandas 3.1, scipy 1.18) + pyarrow, pytest | |

Run Python as `..\.venv\Scripts\python.exe` from `work/` with `$env:PYTHONPATH="Src"`.

## 1. Hard environmental facts (verified)

- **PyTorch cannot load on this machine** (Windows Application Control blocks `torch_python.dll`).
  Everything in Stage 0 must be torch-free: numpy reimplementations of model forward + replay,
  and a pickle-level reader for `.pt` zip checkpoints (map `torch._utils._rebuild_tensor_v2` and
  `torch.*Storage` / `persistent_load` to numpy; read `data/<key>` blobs from the zip).
- Data is not in either archive; AstaZero downloaded from JRC (13 files, ~97 MB) via
  `python -m phantomjam.download --campaign astazero`.
- **Siddharth's checkpoints and per-pair predictions are NOT in the archive** (`Results/runs/`,
  `Results/runs_fixed_budget/` git-ignored; they live on HPC `~/phantom-jam-gns`). This includes the
  verified unconstrained cf-stability baseline (`Results/runs/baseline5_cf_stability_mlp/predictions.json`).
  Only aggregate scores survive (`Results/learned/pass1.json`, `Results/research_audit/registered_pass1.json`).
  => Paired bootstrap vs the unconstrained cf baseline is a **blocker**; implement the comparison
  so it runs automatically when that predictions file is dropped into `work/Inputs/`.
- No training, no cluster jobs in this stage.

## 2. Steps (subagent implements; main session verifies)

### S1 Rebuild frozen data (no rule changes)
`load_openacc` -> `Data/processed/astazero/pairs.parquet`; `events_v4 --campaign astazero` ->
`events_v4.parquet`. Verify: `learn_data.validate_frozen_counts` (59 events, 234 valid D,
171/14/49, test 21/84, 63/7/14); pair rows 539147 / 867 chunks (STATE.md); diff regenerated
`Results/events_v4/astazero/summary.json`+`summary.md` and `Results/stats/drop_report.json` against
the committed copies (do the regeneration into a temp copy or compare by hash before/after; the
committed files must end byte-identical — if the module overwrites them, restore and record).

### S2 Repository reconciliation
SHA-256 every file in both extracts; table: identical / differs / only-in-A / only-in-B.
Explicitly confirm identical: Docs/prereg*.md, Configs/events_v4.toml, Configs/splits/*,
Src/phantomjam/dip_rules.py, events_v4.py, evaluate.py, splits.py, load_openacc.py.
Record Subhi HANDOFF "Nothing has been trained" vs existing checkpoints.

### S3 Torch-free checkpoint reader + model identity
- Read all 15 `src_main/.../Results/models/baseline5_cf_stability_mlp/*.pt`. Dump keys, shapes,
  dtypes, `input_mean`, `input_std`, `controller_type`, `seed`, `best_validation_loss`, history length,
  best epoch. Confirm `raw_weight` keys => softplus-positive weights (monotone), 4,481 params each.
- Verify sign structure numerically: finite-difference derivatives on a grid of supported states
  have f_s>=0, f_dv>=0, f_v<=0 for every checkpoint.
- Recompute each checkpoint's `best_validation_loss` in numpy from the rebuilt data using Subhi's
  exact validation split (training_data.py logic, incl. ACC-min = base `val` split; human/ACC-max
  time-block on platoon3/platoon4 with 15% / 60 s buffer) and Subhi's validation objective
  (acc MSE over all val rows + 0.5*(speed+gap normalized rollout loss) on `fixed_validation_segments`,
  80 transitions, 30 warm-up, chunks need >=81 rows & dt grid atol .02). Also recompute input
  mean/std from Subhi's train split and compare to stored. Agreement to ~1e-4 relative = the
  loader, normalization, data rebuild and split are all verified. Report any mismatch, do not hide it.

### S4 Canonical replay (numpy port of `work/Src/phantomjam/replay.py::replay_events`)
- Same semantics: event_series boundary checks, float32 state, leader x_lead/v_lead from pair
  table, v=clamp(v+dt*a,0), x+=dt*v, gap=x_lead-x, R2 dip via `dip_rules.car_dip_rule` (version 4),
  failures retained with NaN, non_positive_gap flag, still_falling, speed/gap RMSE.
- Model interface: `f(x[n,3] physical [gap,dv,v], c[n] int in TYPES=("human","ACC-min","ACC-max"))`.
  Subhi system for seed k = {human_seed_k, ACC-min_seed_k, ACC-max_seed_k}, each with its own
  stored mean/std.
- Known-answer tests: constant-acceleration model; linear model vs closed-form/loop; a model that
  returns NaN must yield failed rows not dropped rows.

### S5 Evaluate (test split, events_v4, pooled + per controller)
For each seed 0–4 and for the 5-seed mean-D_hat ensemble (secondary, labelled as such):
- `evaluate.score_v2` / `assess.score_available` semantics: Spearman, MAE with event-bootstrap CIs
  (n_boot=1000, seed 0, strata vehicle×setting), pooled and per controller type.
- Completeness: n_required, n_finite, n_failed (+reasons), n_nonfinite, n_non_positive_gap,
  n_still_falling, mean speed/gap RMSE.
- Paired event bootstrap (new strict function: full expected key set, left-join, fail loudly on
  missing/nonfinite, report n) of Spearman AND MAE differences, model − comparator, against:
  (a) unconstrained cf-stability baseline — BLOCKED unless `work/Inputs/cf_baseline_predictions.json`
  exists; (b) Subhi's stored baseline3 IDM and baseline4 IDM-AR(1) test D_hat (record that these
  come from Subhi's simulator); (c) baselines 1/2 refit via `assess.fit_simple_baselines`.
- Unpaired reference rows from stored aggregates: Siddharth primary monotone seeds 0–4 and cf
  baseline (pooled + per type) from `Results/learned/pass1.json` — clearly marked "stored, not rerun".

### S6 Inconsistency audits
- **Labeling**: Subhi `Results/models/baseline5_cf_stability_mlp/` = "Subhi independent monotone
  MLP + rollout" (not cf-stability). Write `model_identity_manifest.json`.
- **AR(1) sigma**: read Subhi `idm_ar1.py`, `idm_ar1_replay.py`, `ar1_parameters.json` and
  Siddharth `baseline4.py`/`replay.py`. Determine each convention from code; give converted values
  (stationary = innovation/sqrt(1-rho^2)) per controller.
- **IDM simulator**: Subhi `idm.py` calibration leader-displacement update vs `idm_replay.py`
  replay; replay Subhi's IDM params (`idm_parameters.json`) through the canonical numpy replay and
  compare per-pair D_hat to his stored `baseline3_dhat_amendment3_test` (max/mean abs diff, Spearman
  of each). Same for monotone checkpoints if Subhi stored any replay (he did not — confirm).
- Training-protocol differences table (rollout length hard-coded 81/80, 0.5 weight, combined val
  selection, 300 steps/epoch vs Siddharth 73, actual epochs from histories, normalization per type
  vs Siddharth global, Subhi init U(0,1/n) vs Siddharth U(.5/n,1.5/n)).

### S7 Deliverables in `work/Results/stage0/`
`comparison_table.csv` + `comparison_table.md`, `predictions/<model>.csv` (per pair),
`paired_bootstrap.json`, `checkpoint_audit.json`, `model_identity_manifest.json`,
`repo_reconciliation.csv/.md`, `inconsistencies.md`, `provenance_manifest.json` (SHA-256 of every
input file, code file, output; python/pkg versions; command lines; timestamps), `README.md`
(how to reproduce: exact commands). One entry point:
`python -m phantomjam.stage0.run_all` (idempotent, ~minutes).
Tests: `work/Tests/test_stage0_*.py` with pytest, synthetic only.

## 3. Review gates (main session)
G1 data counts + frozen hashes. G2 checkpoint val-loss recomputation agreement. G3 replay known
answers + tests pass. G4 numbers sanity (spot-recompute one Spearman by hand). G5 no writes outside
allowed paths (hash the two `src_*` trees before/after).
