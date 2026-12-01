# Repository reconciliation (S2)

Trees: `src_sidold/phantom-jam-gns-sidold-main` (A, Siddharth) vs `src_main/phantom-jam-gns-main` (B, Subhi). SHA-256 of every file (excluding `__pycache__`).

| status | files |
| --- | --- |
| differs | 3 |
| identical | 213 |
| only_in_main | 54 |
| only_in_sidold | 379 |

## Files that must be identical (prereg*, events_v4.toml, splits, frozen modules)

| path | status | identical ignoring CRLF |
| --- | --- | --- |
| Configs/events_v4.toml | identical | True |
| Configs/splits/by_day.toml | identical | True |
| Configs/splits/by_run.toml | identical | True |
| Configs/splits/by_run_time_blocks.toml | identical | True |
| Configs/splits/lovo.toml | identical | True |
| Docs/prereg.md | identical | True |
| Docs/prereg_amendment_1.md | identical | True |
| Docs/prereg_amendment_2.md | identical | True |
| Docs/prereg_amendment_3.md | identical | True |
| Docs/prereg_draft.md | identical | True |
| Docs/prereg_rationale.md | identical | True |
| Src/phantomjam/dip_rules.py | identical | True |
| Src/phantomjam/evaluate.py | identical | True |
| Src/phantomjam/events_v4.py | identical | True |
| Src/phantomjam/load_openacc.py | identical | True |
| Src/phantomjam/splits.py | identical | True |

All explicitly required files identical: **True**.

## differs (3)

| path | identical ignoring CRLF |
| --- | --- |
| .gitignore | False |
| HANDOFF.md | False |
| requirements.txt | False |

## only_in_main (54)

| path |
| --- |
| Results/baselines_12/baseline1_predictions_test.csv |
| Results/baselines_12/baseline1_scores_test.csv |
| Results/baselines_12/baseline2_predictions_test.csv |
| Results/baselines_12/baseline2_scores_test.csv |
| Results/baselines_12/fit_metadata.json |
| Results/models/baseline3_idm/baseline3_dhat_amendment3_test.csv |
| Results/models/baseline3_idm/baseline3_dhat_amendment3_test.parquet |
| Results/models/baseline3_idm/baseline3_scores_amendment3_test.csv |
| Results/models/baseline3_idm/idm_parameters.json |
| Results/models/baseline4_idm_ar1/ar1_parameters.json |
| Results/models/baseline4_idm_ar1/baseline4_dhat.csv |
| Results/models/baseline4_idm_ar1/baseline4_dhat.parquet |
| Results/models/baseline4_idm_ar1/baseline4_dhat_amendment3_test.csv |
| Results/models/baseline4_idm_ar1/baseline4_dhat_amendment3_test.parquet |
| Results/models/baseline4_idm_ar1/baseline4_per_controller_metrics_input.csv |
| Results/models/baseline4_idm_ar1/baseline4_scores_amendment3_test.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_0.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_0.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_1.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_1.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_2.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_2.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_3.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_3.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_4.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-max_seed_4.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_0.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_0.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_1.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_1.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_2.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_2.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_3.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_3.pt |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_4.csv |
| Results/models/baseline5_cf_stability_mlp/ACC-min_seed_4.pt |
| Results/models/baseline5_cf_stability_mlp/human_seed_0.csv |
| Results/models/baseline5_cf_stability_mlp/human_seed_0.pt |
| Results/models/baseline5_cf_stability_mlp/human_seed_1.csv |
| Results/models/baseline5_cf_stability_mlp/human_seed_1.pt |
| Results/models/baseline5_cf_stability_mlp/human_seed_2.csv |
| Results/models/baseline5_cf_stability_mlp/human_seed_2.pt |
| Results/models/baseline5_cf_stability_mlp/human_seed_3.csv |
| Results/models/baseline5_cf_stability_mlp/human_seed_3.pt |
| Results/models/baseline5_cf_stability_mlp/human_seed_4.csv |
| Results/models/baseline5_cf_stability_mlp/human_seed_4.pt |
| Src/phantomjam/idm.py |
| Src/phantomjam/idm_ar1.py |
| Src/phantomjam/idm_ar1_replay.py |
| Src/phantomjam/idm_replay.py |
| Src/phantomjam/monotone_mlp.py |
| Src/phantomjam/test_monotone_mlp.py |
| Src/phantomjam/train.py |
| Src/phantomjam/training_data.py |

## only_in_sidold (379) - by top-level folder

{'Results': 331, 'Src': 20, 'Docs': 11, 'Tests': 9, 'Jobs': 2, '.gitattributes': 1, 'AGENTS.md': 1, 'Configs': 1, 'STATE.md': 1, 'TASKS.md': 1, 'requirements-hpc.txt': 1}

Full per-file listing: `repo_reconciliation.csv`.

## 'Nothing has been trained' vs existing checkpoints

- `sidold/HANDOFF.md`: ["Status, 24 Nov 2026. Person 1's work is done: repository, data audits of all seven openACC campaigns, pair tables, splits, statistics, `score()`, the pre-registration, event extraction, **amendment 1 and the amended event extraction (v2)**, **amendment 2 and events v3**, **amendment 3, four new datasets audited (three included) and events v4**, `score_v2()` and `pass1_v2()`. Nothing has been trained. You build the model and the five baselines and run Pass 1. **Pass 1 is scored under A3 (Spearman of D̂ against D) and judged on the pooled AstaZero test set only (A7, unchanged by amendment 3 A11), on the v4 D** (amended analysis (3)). v3 (amended (2)), v2 (amended) and the registered AUROC result (v1) are reported alongside. The new datasets are a secondary analysis only. **Amendment 3 (A12) freezes every event, window, dip, floor and label rule: anything later is a reported deviation.**"]
- `sidold/STATE.md`: no such statement
- `main/HANDOFF.md`: ["Status, 24 Nov 2026. Person 1's work is done: repository, data audits of all seven openACC campaigns, pair tables, splits, statistics, `score()`, the pre-registration, event extraction, **amendment 1 and the amended event extraction (v2)**, **amendment 2 and events v3**, **amendment 3, four new datasets audited (three included) and events v4**, `score_v2()` and `pass1_v2()`. Nothing has been trained. You build the model and the five baselines and run Pass 1. **Pass 1 is scored under A3 (Spearman of D̂ against D) and judged on the pooled AstaZero test set only (A7, unchanged by amendment 3 A11), on the v4 D** (amended analysis (3)). v3 (amended (2)), v2 (amended) and the registered AUROC result (v1) are reported alongside. The new datasets are a secondary analysis only. **Amendment 3 (A12) freezes every event, window, dip, floor and label rule: anything later is a reported deviation.**"]

Subhi's `Results/models/baseline5_cf_stability_mlp/` holds 15 trained `.pt` checkpoints + 15 history CSVs (3 controller types x 5 seeds), so the HANDOFF statement is stale in `src_main`.
