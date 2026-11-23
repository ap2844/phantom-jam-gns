# HANDOFF: Person 1, first half (repo, audit, pair table, splits, statistics, score)

Status, 24 Nov 2026: tasks 1–9 are done and the tests pass. All pre-registration choices and implementation details are decided by Anirudh (pending team agreement); see `Docs/prereg_draft.md`. No events, depth ratios D, labels or event counts have been computed on the AstaZero data. The repo is on GitHub (private), as `phantom-jam-gns`.

**Pre-registration time stamp: commit `52e0b577ca847a54536715a8fdf4c21d2da8294e` ("pre-registration", 24 Nov 2026 00:11 +0300), which adds `Docs/prereg.md` alone. No event, dip, D or label existed on any campaign before it.**

## What was built and where

| Path | What |
| --- | --- |
| `Src/phantomjam/load_openacc.py` | Metadata parser, raw reader and pair-table builder, with drop report |
| `Src/phantomjam/splits.py` | Four split options, assigned per chunk |
| `Src/phantomjam/stats.py` | Speed SD and η grid, gap bands, sparse bins, near-equilibrium share, time per type |
| `Src/phantomjam/evaluate.py` | `score()`, AUROC, balanced accuracy, grouped bootstrap |
| `Src/phantomjam/config.py` | TOML loading and repo-relative paths |
| `Configs/data.toml`, `stats.toml`, `eval.toml`, `splits/*.toml` | Every threshold and choice |
| `Tests/` | Synthetic-data tests for the parser, splits, stats and score |
| `Checks/` | C1–C7 check scripts (C7, the dip-window margin, is synthetic) |
| `Docs/prereg_rationale.md` | Reasons and numbers behind each prereg choice, with a Decisions log |
| `Configs/baselines.toml` | Baselines 1–5: methods, IDM bounds, Kalman AR(1) fit, cf-stability settings and forced changes |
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
pytest
```

The pre-push size check is in `CLAUDE.md`.

Python 3.11+ is required (`tomllib`). Pinned: numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, pyarrow 26.0.1, matplotlib 3.11.2, pytest 9.2.0. Torch is not included yet.

## Pair table schema (`Data/processed/pairs.parquet`, 539,147 rows, 867 chunks)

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

## Drop counts (absolute 0.2 m/s reading; full tables in `Docs/data_audit.md` §5)

| Rule | Rows dropped |
| --- | --- |
| Raw pair rows (134,916 file rows × 4 followers) | 539,664 |
| Gap outside [0.5, 120] m (all in platoon3, IVS1 > 120 m) | 96 |
| ṡ–Δv consistency, abs 0.2 m/s, SG ṡ | 132 |
| Segment shorter than 60 s (2 fragments, both ACC-min, 28.9 s) | 289 |
| Chunk tail | 0 |
| **Kept** | **539,147 (99.90%)** |

Every file keeps at least 99.6%.

## Statistics (`Results/stats/stats.json`, `Docs/data_audit.md` §7–8)

- **Speed SD** (follower v), pooled / within-chunk: overall 4.86 / 3.56; human 4.51 / 3.01; ACC-min **5.04 / 3.77**; ACC-max 4.18 / 3.08 m/s.
- **η grid**, ACC-min within-chunk SD (suggested reference), for 0, 2, 3.5, 5, 7, 10, 15%: 0, 0.075, 0.132, 0.188, 0.264, 0.377, 0.565 m/s. Under the ACC-min pooled SD: 0, 0.101, 0.176, 0.252, 0.353, 0.504, 0.755 m/s.
- **Time** (follower-hours, raw → pair table): human 3.13 → 3.13, ACC-min 10.49 → 10.48, ACC-max 1.37 → 1.37. Table 4 lists human 3.12 h and ACC 15.59 h. The files match both if the ACC figure includes the leader in all 10 runs (11.86 + 3.75 = 15.60 h).
- **Gap band** 5–95% per 2 m/s speed bin, overall and per type. ACC-max gaps are about twice ACC-min gaps at the same speed.
- **Sparse bins** (< 600 rows) are excluded from margin curves: human 2–12 m/s; ACC-min 34–36; ACC-max 0–14; pooled 34–36.
- **Near-equilibrium share** (v ≥ 2 m/s, |Δv| < 0.5, |a| < 0.2, held for 5 s): 0.38 overall (human 0.27, ACC-min 0.39, ACC-max 0.57).

## Split options (rows per type in `Docs/data_audit.md` §6)

1. `by_run`: test platoon10 (human), platoon9 and 050719_platoon1 (ACC-min); val platoon8. Cannot test ACC-max.
2. `by_day`: train 4 Jul, test 5 Jul. Tests ACC-min only.
3. `lovo`: four follower-vehicle folds. Every type is tested, but neighbouring pairs see the same perturbations in train. The BMW fold is also the position-3 fold.
4. `by_run_time_blocks`: option 1 plus the last 30% of platoon4 as test, with a 60 s buffer. ACC-max gets 13,172 test rows. This is a weaker test than a held-out run.

## Decided on 21 Nov 2026

- **0.2 rule:** absolute 0.2 m/s with SG ṡ is the default. The relative reading and its 0.5 m/s |Δv| floor are kept in config as a reference only.
- **Speed bins:** 2 m/s. Margin curves exclude sparse bins and say so.

## Decided on 24 Nov 2026 (chosen by Anirudh, pending team agreement; full text in `Docs/prereg_draft.md`)

**Decisions:** label 1.05 primary (1.02 and 1.00 reported); event rule A; split `by_run_time_blocks` primary, `lovo` separate; small types judged within type only with at least 10 growing and 10 dying labelled pairs, each class from at least 5 events, overall AUROC always judged, "wide interval" flag below 20 pairs; dip magnitude (b); noise reference 3.77 m/s; near-equilibrium as in section 6 of the draft; five baselines; event count reported against 39 and 102.

**Implementation details:**
1. Dip window anchored on the leader's fall: start level over the 5 s before it, dip from it to leader recovery + 20 s (`Checks/c7_search_margin.py`).
2. Non-recovering follower dips are kept; counts and a sensitivity run are reported.
3. Overlapping events merge by the leader's windows, no cap.
4. Short-gap baseline: score −h, cut fitted on training labels only.
5. IDM: training split, per type, rollout fit, `differential_evolution` seed 0, bounds in `Configs/baselines.toml`, δ = 4.
6. ACC-min on 4 and 5 Jul is one type; day breakdown is descriptive.
7. Events found on whole contiguous runs, assigned by whole window; events crossing the cut, touching the buffer or needing a dropped sample are excluded.

**Baselines 4 and 5:** AR(1) fitted by the Kalman likelihood (speed noise 0.02 m/s) on the IDM's unexplained acceleration, 20 seeds. cf-stability v2.2.0 with its published settings and six forced changes, all in `Configs/baselines.toml`: one MLP per controller type; early stopping on platoon8 for ACC-min and on the last 15% of their own training data (60 s buffer) for human and ACC-max; optimiser Adam (Gorodnichev and Moseva 2026, section 4.3).

## Open

1. ☐ Team agreement on every item in `Docs/prereg_draft.md`.
2. ☐ Then commit `Docs/prereg.md` (the commit hash is the time stamp). No events, D or labels before that.
3. ☑ D̂ for model-based predictors (baselines 3, 4, 5 and our model), decided 24 Nov 2026: pair mode, each follower replayed against its recorded direct leader, simulated dip measured with the label's window and depth rules, D̂ = simulated follower depth ÷ recorded leader depth; deterministic for 3, 5 and our drift, mean over 20 seeds for 4 (`Configs/baselines.toml`, `[common.dhat_model_based]`).
4. Not a prereg item: the 10 smaller config choices from 21 Nov (chunk tails merged, minimum fragment 60 s, SG order 2) stay as built.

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
- No torch, no model, no baselines trained, no cluster use. The cf-stability v2.2.0 code (not data) was downloaded once to read its settings; nothing from it was run.
- No collaborators or settings changed on GitHub.
