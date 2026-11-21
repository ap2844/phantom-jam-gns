# HANDOFF: Person 1, first half (repo, audit, pair table, splits, statistics, score)

Status, 21 Nov 2026: tasks 1–8 are done and the tests pass (18). No events, depth ratios D, labels or event counts have been computed on the AstaZero data. The GitHub repo has not been created yet.

## What was built and where

| Path | What |
| --- | --- |
| `Src/phantomjam/load_openacc.py` | Metadata parser, raw reader and pair-table builder, with drop report |
| `Src/phantomjam/splits.py` | Four split options, assigned per chunk |
| `Src/phantomjam/stats.py` | Speed SD, gap bands, near-equilibrium share, time per type |
| `Src/phantomjam/evaluate.py` | `score()`, AUROC, balanced accuracy, grouped bootstrap |
| `Src/phantomjam/config.py` | TOML loading and repo-relative paths |
| `Configs/data.toml`, `stats.toml`, `eval.toml`, `splits/*.toml` | Every threshold and choice |
| `Tests/test_score.py`, `test_load_openacc.py`, `test_splits.py` | Synthetic-data tests |
| `Checks/` | C1–C5 check scripts, copied verbatim |
| `Docs/data_audit.md` | File audit, drop counts, splits, statistics |
| `Docs/prereg_draft.md` | DRAFT pre-registration, not agreed |
| `Results/stats/stats.json`, `drop_report.json` | Committed statistics |
| `Data/processed/pairs.parquet` | Pair table (git-ignored) |

## Folder layout and naming rule

Top-level folders have an initial capital only (`Src`, `Tests`, `Checks`, `Configs`, `Docs`, `Data`, `Results`, `Jobs`). Everything below them is lowercase. File names are unchanged: Python files are lowercase and root files keep their usual names. The rule is written in `CLAUDE.md`.

The old `data/` folder was moved to `Data/`. All 13 raw files (100,488,029 bytes) were checked after the move.

Imports work through the lowercase package `Src/phantomjam/`, installed with `pip install -e .`. pytest finds it through `pythonpath = ["Src"]` in `pyproject.toml`, without an install.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m phantomjam.load_openacc     # pair table + drop report
python -m phantomjam.splits           # per-type counts, all split configs
python -m phantomjam.stats            # Results/stats/stats.json
pytest                                # 18 tests
```

Python 3.11+ is required (`tomllib`). Pinned: numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, pyarrow 26.0.1, matplotlib 3.11.2, pytest 9.2.0. Torch is not included yet.

## Pair table schema (`Data/processed/pairs.parquet`, 526,981 rows)

| Column | Type | Meaning |
| --- | --- | --- |
| run_id | category | `YYYY-MM-DD_platoonN` |
| file | category | source CSV name |
| date | category | `YYYY-MM-DD` |
| position | int8 | follower position, 2–5 (1 = platoon leader) |
| follower_vehicle | category | e.g. `Tesla(Model3)` (metadata spelling) |
| leader_vehicle | category | vehicle directly ahead |
| controller_type | category | `human`, `ACC-min` or `ACC-max`, from the follower's Driver column plus Distance_setting (checked against the ACC flag) |
| t | float | s, file time rounded to 0.1 |
| v_lead, v | float | m/s, raw Doppler speed of the leader and the follower |
| gap | float | m, IVS_{position−1}, bumper to bumper |
| dv | float | m/s, v_lead − v |
| a | float | m/s², 11-sample Savitzky–Golay (order 2) derivative of v, computed on the full raw series |
| x_lead | float | m, trapezoidal integral of v_lead from the start of the file (pair-local frame) |
| x | float | m, x_lead − gap |
| chunk_id | str | `{run_id}_p{position}_c{NNN}`, 60 s chunks (the tail is merged, so chunks are 60 to under 120 s) |

Rows are sorted by file, position and t. Chunks never cross a dropped sample.

## `score()` signature

```python
from phantomjam.evaluate import score
score(predictions, events, threshold=1.0, n_boot=1000, ci=0.95, seed=0,
      strata=("vehicle", "setting"), group_col="controller_type",
      pred_col="D_hat", label_col="label") -> pd.DataFrame
```

- `predictions` has one row per (event_id, pair_id), with column `D_hat`.
- `events` has the same keys, plus `label` (1 grows, 0 dies, NaN dead band), `controller_type`, `vehicle` and `setting`.
- It returns one row per group (`overall` and each type present), with these columns: n_events, n_pairs, n_grow, n_die, n_excluded, auroc and auroc_lo/hi, bacc and bacc_lo/hi, and the number of valid resamples.
- The bootstrap resamples whole events within strata. An event's stratum is the combination of the distinct vehicle and setting values among its pairs. `Configs/eval.toml` holds the defaults.

## Drop counts (default reading; full table in `Docs/data_audit.md` §5)

| Rule | Rows dropped |
| --- | --- |
| Raw pair rows (134,916 file rows × 4 followers) | 539,664 |
| Gap outside [0.5, 120] m (all in platoon3, IVS1 > 120 m) | 96 |
| ṡ–Δv consistency (relative, SG) | 873 |
| Segment shorter than 60 s (69 fragments) | 11,714 |
| Chunk tail | 0 |
| **Kept** | **526,981 (97.65%)** |

Platoon3 keeps only 89.7%. Every other file keeps at least 96.4%.

## Statistics (`Results/stats/stats.json`, `Docs/data_audit.md` §7–8)

- **Speed SD** (follower v, pair table): overall **4.80 m/s**; human 4.44, ACC-min 4.97, ACC-max 4.18. Within-chunk SD: 3.59 overall (2.94 / 3.81 / 3.06). 3–7% of the overall SD is 0.14–0.34 m/s.
- **Time** (follower-hours, raw → pair table): human 3.13 → 2.95, ACC-min 10.49 → 10.33, ACC-max 1.37 → 1.37. Table 4 lists human 3.12 h and ACC 15.59 h. The files match both if the ACC figure includes the leader in all 10 runs (11.86 + 3.75 = 15.60 h).
- **Gap band** 5–95% per 2 m/s speed bin, overall and per type. ACC-max gaps are about twice ACC-min gaps at the same speed.
- **Near-equilibrium share** (|Δv| < 0.5, |a| < 0.2, held for 5 s): 0.39 overall (human 0.27, ACC-min 0.40, ACC-max 0.57). The 0–2 m/s bin is mostly standstill.

## Split options (rows per type in `Docs/data_audit.md` §6; none chosen)

1. `by_run`: test platoon10 (human), platoon9 and 050719_platoon1 (ACC-min); val platoon8. Cannot test ACC-max.
2. `by_day`: train 4 Jul, test 5 Jul. Tests ACC-min only.
3. `lovo`: four follower-vehicle folds. Every type is tested, but neighbouring pairs see the same perturbations in train. BMW is always at position 3.
4. `by_run_time_blocks`: option 1 plus the last 30% of platoon4 as test, with a 60 s buffer. ACC-max gets 13,325 test rows. This is a weaker test than a held-out run.

## Open decisions

1. **The 0.2 consistency reading.** The default is relative: |ṡ − Δv| > 0.2·max(|Δv|, 0.5 m/s), with ṡ from the SG filter.
   - Direct losses are 0.05–0.46% under relative and 0–0.06% under absolute.
   - The real effect is fragmentation. The relative reading removes 6% of human time (37 short fragments, mostly platoon3 position 2). The absolute reading removes none.
   - The |Δv| floor (0.5 m/s) is my addition and also needs agreeing.
   - All four variants are in `Configs/data.toml` and `Docs/data_audit.md` §5.1.
2. **Split choice**: one of the four options above.
3. **Speed bin width**: 2 m/s is proposed; the reasons are in the audit, §8.2.
4. **Near-equilibrium definition**, and whether to exclude standstill (proposal: v ≥ 2 m/s).
5. **Controller-type mapping**: human / ACC-min / ACC-max per follower from the Driver column. The leader is always ACC and is never a follower in the table. Agree whether ACC-min on 4 Jul and on 5 Jul should be treated as one type.
6. **Speed-SD reference** for the noise levels: pooled or within-chunk, overall or per type.
7. **Chunk tails**: merged (default) or dropped. Minimum fragment length: 60 s (config).
8. **SG polynomial order**: 2 (config). The page gives only the window length.

## Differences from the expected layout

The expected layout was confirmed in every respect: the 45 identical column names, metadata, run modes, 0.1 s step from 1.0 s, and the IVS definition (checked against the speed difference, correlation ≥ 0.999). Small findings:

- The leader shows `ACC` in Driver1 in the manual files, consistent with the notes. The ACC = 0 flag describes the followers.
- The Distance_setting rows of platoon3 and platoon10 have no trailing commas.
- Time values carry floating-point drift (1e-12), so the parser rounds them.
- Audi(A8) always leads and BMW(X5) is always third.
- There are no NaNs and no negative IVS. The minimum IVS is 1.18 m. 96 samples are over 120 m (platoon3 IVS1).
- Raw-difference ṡ is barely noisier than SG ṡ. IVS noise is much lower than the 2 cm assumed.
- Table 4's ACC hours appear to include the leader (see above).

## Not done (by design)

- No events, D, labels or event counts on real data, and neither event rule has been run.
- No torch, no model, no baselines, no cluster use, no downloads.
- GitHub repo not created; waiting for approval (task 9).
