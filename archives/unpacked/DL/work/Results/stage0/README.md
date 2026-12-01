# Stage 0 / 0B outputs

Reproduce (Windows PowerShell 5.1, from `DL\work`):

```
$env:PYTHONPATH = "Src"
..\.venv\Scripts\python.exe -m phantomjam.stage0.run_all            # ~ minutes, deterministic
..\.venv\Scripts\python.exe -m phantomjam.stage0.run_all --rebuild-data   # also re-runs load_openacc + events_v4 under the Results guard
..\.venv\Scripts\python.exe -m pytest Tests/test_stage0_*.py -q
```

PyTorch and scipy's compiled linear-algebra extension are blocked on this machine; nothing here imports torch. A numpy scipy shim
(`Src/phantomjam/stage0/scipy_shim.py`) is installed automatically on `import phantomjam.stage0`.

Files: `comparison_table.csv/.md`, `predictions/<model>.csv` (per pair), `paired_bootstrap.json`, `checkpoint_audit.json`,
`model_identity_manifest.json`, `repo_reconciliation.csv/.md`, `inconsistencies.md`, `idm_ar1_check.json`, `s1_data_verification.json`,
`provenance_manifest.json`, `s1_regenerated/` (regenerated copies of committed files that the frozen modules overwrite).

Unconstrained cf baseline: BLOCKED unless `work/Inputs/cf_baseline_predictions.json` exists (copy of HPC
`~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json`, JSON records with event_id, pair_id, D_hat).

Last command: `python -m phantomjam.stage0.run_all `
