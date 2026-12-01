# HANDOFF — Stage 0 / 0B (status log; append, never rewrite history)

Read `STAGE0_PLAN.md` first. This file records what is DONE and VERIFIED, in order.

## Context in one paragraph
Project: learned car-following acceleration law a=f(s,dv,v,c) on OpenACC AstaZero; score = per-event
amplification ratio D (R2 capped dip, events_v4, frozen by prereg amendments 1–3). Siddharth's repo
(`src_sidold`) holds the primary shared-weight monotone MLP (4,739 params; zero-noise test Spearman
≈0.843, 5 seeds) and the verified *unconstrained* cf-stability MLP baseline (stored pooled Spearman
0.879, MAE 0.048) — but their checkpoints/predictions are on HPC, not in the zip. Subhi's repo
(`src_main`) has 15 checkpoints labelled `baseline5_cf_stability_mlp` that are actually independent
per-controller **monotone** MLPs trained with acc-MSE + 0.5·rollout loss. Stage 0/0B = evaluate those
through the frozen v4 replay, reconcile the two repos, document inconsistencies. No training.

## Log
- 2026-11-30 (Opus): extracted both zips to `src_sidold/`, `src_main/` (pristine). Tree hashes in
  `pristine_tree_hashes_before.txt` (src_sidold 595 files 7745372b…, src_main 270 files b2b71efa…).
- Created `work/` = copy of src_sidold; `.venv` (system site pkgs + pyarrow 26.0.1, pytest).
- Downloaded AstaZero (13 files, user-approved) to `work/Data/raw/astazero`.
- Found: torch blocked by Windows App Control → torch-free numpy path required.
- Found: Siddharth `Results/runs*` absent → cf-baseline paired bootstrap blocked (needs
  `~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json` from HPC).
- Dispatched S1–S7 to Sonnet subagent.

## Opus review (2026-11-30) — Stage 0/0B CLOSED except blocker B1
- Re-verified independently: pristine tree hashes unchanged; 39/39 stage0 tests pass; seed-0
  Spearman .8591 / MAE .0530 recomputed by hand from predictions CSV (matches).
- Final write-up: `work/Results/stage0/STAGE0_REPORT.md` (table, blockers, recommendation).
- Key finding: monotone variants (shared or independent+rollout) all ≈.84–.86 pooled, ACC-min
  .71–.74; unconstrained cf MLP (stored) .879 pooled, ACC-min .828 → sign constraint is the leading
  suspect. ACC-min checkpoints selected at epochs 74–95 (possible budget limit).
- B1: need HPC `~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json` →
  `work/Inputs/cf_baseline_predictions.json`, then rerun run_all.
- B2: torch AND scipy compiled parts blocked on this machine; training must run elsewhere.
- NEXT = Stage 1a (see STAGE0_REPORT §6): Subhi pipeline with PositiveLinear→nn.Linear, 5 seeds ×
  3 controllers + monotone ACC-min 200-epoch budget control (20 fits), on HPC/GPU machine only after
  user approval. Evaluate with `phantomjam.stage0` harness (copy predictions back as CSV/JSON).

## Next agent: how to resume
1. `cd C:\Users\Anvay 4\Downloads\DL\work; $env:PYTHONPATH="Src"`
2. Check `Results/stage0/` and the latest log entry above; rerun `..\.venv\Scripts\python.exe -m phantomjam.stage0.run_all` if it exists.
3. Continue from the first unchecked review gate in STAGE0_PLAN.md §3.
- 2026-11-30 (Sonnet agent) FINDING: scipy submodules signal/integrate/stats ALSO blocked (cython_blas DLL). Fix: Src/phantomjam/stage0/scipy_shim.py (numpy ports of savgol_filter, cumulative_trapezoid, rankdata), auto-installed on `import phantomjam.stage0`. Frozen modules untouched.
- 2026-11-30 (Sonnet agent) S1 DONE: load_openacc -> 539,147 pair rows / 867 chunks (match STATE.md); events_v4 --campaign astazero -> 59 events, 236 pairs, 234 valid D; validate_frozen_counts passed (171/14/49; test 21 events/84 pairs 63/7/14). Regenerated Results/stats/drop_report.json, Results/events_v4/astazero/summary.{json,md} are IDENTICAL to committed after CRLF->LF normalisation (Windows writes CRLF => byte-different); Results/events_v4/summary.md (all-campaign overview) differs only because other campaigns' parquets are absent. All four restored byte-for-byte from src_sidold; copies of regenerated versions kept in work/Results/stage0/s1_regenerated/. Whole Results tree verified byte-identical to pre-run hashes.
- 2026-11-30 (Sonnet agent) S2 DONE: 213 identical, 3 differ (.gitignore, HANDOFF.md, requirements.txt), 379 only in sidold, 54 only in main (Subhi's 15 .pt + csv, baseline3/4 per-pair, baselines_12, idm*.py, monotone_mlp.py, train.py, training_data.py). All prereg*/events_v4.toml/splits/dip_rules/events_v4/evaluate/splits/load_openacc identical. -> Results/stage0/repo_reconciliation.{csv,md}. Subhi HANDOFF still says 'Nothing has been trained' (inherited text) though 15 checkpoints exist.
- 2026-11-30 (Sonnet agent) S3 DONE (code: stage0/ptload.py, nets.py, subhi_data.py, checkpoint_audit.py): all 15 .pt read torch-free; 4,481 params each, raw_weight keys; derivative signs f_s>=0,f_dv>=0,f_v<=0 hold for all 15 (analytic + finite diff, float64). Stored input_mean/std == recomputed (max abs diff 0.0). best_validation_loss recomputed: max rel error 4.4e-6 (human_seed_0), others <=1.6e-7. Split/normalisation/data rebuild/loader verified.
- 2026-11-30 (Sonnet agent) S4 DONE (stage0/replay_np.py): float32 numpy port of replay_events; Subhi seeds 0-4 on 84 test pairs run with 0 failures, quick pooled Spearman ~0.84-0.86, MAE ~0.053.
- 2026-11-30 20:52 (Sonnet agent) S5-S7: run_all completed in 42s; see Results/stage0/comparison_table.md
- 2026-11-30 20:55 (Sonnet agent) S5-S7: run_all completed in 39s; see Results/stage0/comparison_table.md
- 2026-11-30 20:57 (Sonnet agent) S5-S7: run_all completed in 40s; see Results/stage0/comparison_table.md
- 2026-11-30 20:57 (Sonnet agent) S5-S7: run_all completed in 39s; see Results/stage0/comparison_table.md
- 2026-11-30 (Sonnet agent) S5 DONE: Subhi monotone seeds 0-4 canonical replay, 84/84 finite, 0 failed/non-positive-gap/still-falling. Pooled Spearman/MAE: s0 .859/.053, s1 .845/.053, s2 .856/.053, s3 .843/.054, s4 .859/.053, ensemble(5-mean, secondary) .851/.053. Comparators (pooled): baseline1 .611/.264, baseline2 .443/.208, Subhi stored IDM .697/.111, stored IDM-AR1 .097/.121, canonical replay of Subhi IDM params .771/.116. Paired bootstrap (ensemble - comp, Spearman): b1 +.240[.131,.346], b2 +.408[.256,.558], stored IDM +.155[.061,.271], stored AR1 +.755[.606,.904], canonical IDM +.081[.014,.169]. cf unconstrained baseline: BLOCKED (needs work/Inputs/cf_baseline_predictions.json from HPC ~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json); stored unpaired 0.879/0.048 kept as reference.
- 2026-11-30 (Sonnet agent) S6 DONE: AR(1) sigma: Subhi=innovation SD, Siddharth=stationary SD (Subhi stationary: human .673, ACC-min .839, ACC-max .421). Subhi stored baseline3 D_hat uses RECORDED follower start level (not simulated R2 start) -> max |dD_hat| .116 vs canonical (Spearman .697 vs .771); update equations otherwise identical (diff 4e-13). Calibration gap update (dt*v_lead[i+1]) differs slightly from replay (x_lead displacement): speed up to .156 m/s. Canonical replay of Subhi IDM params reproduces Siddharth stored per-type baseline3 Spearman (ACC-min .652 vs .651, human .738 vs .753, ACC-max -.095 vs -.095). Subhi stored no monotone replay outputs.
- 2026-11-30 (Sonnet agent) S7 DONE: all deliverables in work/Results/stage0 (comparison_table, predictions/, paired_bootstrap.json, checkpoint_audit.json, model_identity_manifest.json, repo_reconciliation, inconsistencies.md, idm_ar1_check.json, provenance_manifest.json, README.md). 39 pytest tests (Tests/test_stage0_*.py) pass. run_all deterministic (outputs byte-identical across runs). work/Results (committed paths) byte-identical to pre-run; src_sidold/src_main unmodified (file counts and mtimes unchanged).
