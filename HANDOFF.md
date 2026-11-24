# HANDOFF to Person 2

Status, 24 Nov 2026. Person 1's work is done: repository, data audits of all seven openACC campaigns, pair tables, splits, statistics, `score()`, the pre-registration, event extraction, **amendment 1 and the amended event extraction (v2)**, and `score_v2()`. Nothing has been trained. You build the model and the five baselines and run Pass 1. **Pass 1 is now scored under amendment 1, A3** (Spearman of D̂ against D); the registered AUROC result is reported alongside as the registered analysis.

**Pre-registration time stamp:** commit `52e0b577ca847a54536715a8fdf4c21d2da8294e` ("pre-registration", 24 Nov 2026 00:11 +0300). It adds `Docs/prereg.md` alone. No event, dip, D or label existed on any campaign before it. `Docs/prereg.md` is never edited. Any change is a deviation recorded in `Results/events/deviations.md` (or a later deviations file) with its reason.

**Amendment 1 time stamp:** commit `f9df7858421cf7c75d29898be72c0e96b5826abd` ("prereg amendment 1", 24 Nov 2026 00:25 +0300). It adds `Docs/prereg_amendment_1.md` alone, after the v1 labels were seen and before any v2 event, D or label, and before any model or baseline prediction.

**Amendment 2 time stamp:** commit `8c0e52e5d23c810937be8fb8acab68703f7fc1e2` ("prereg amendment 2", 24 Nov 2026 06:30 +0300). It adds `Docs/prereg_amendment_2.md` alone, after the v2 labels were seen and before any v3 event table, D or label, and before any model or baseline prediction (no D̂ exists). The floor check it cites, `Checks/c8_dip_floor.py`, was committed just before it (commit `5d9639c`).

**Read this first, before anything else:**
1. `Results/events/deviations.md`, item D1: under the registered rules the primary test set has 44 growing and 0 dying pairs, so the registered Pass 1 cannot be evaluated. It stays reported as the registered analysis.
2. `Docs/prereg_amendment_1.md`: the team's answer to D1. A1 event rule v2 (held slowdowns, depth on the deceleration phase), A2 data quality per pair, **A3 scoring (Spearman of D̂ against D, interval from resampling whole events; MAE; AUROC only where the small-type rule is met)**, A4 everything v2 is labelled "amended analysis".
3. `Results/events_v2/deviations.md`, **V2 and V5**. V2: under v2 the dip window closes before many human followers reach their lowest speed (19 of 28 human pairs; 13 of the 18 human "dies"), so the human labels need the prereg 4.3 sensitivity next to them. V5: two scoring points A3 does not settle (a constant baseline's Spearman; within-type judging). **The team decides V2 and V5 before any D̂ is looked at**, and records the decision as a deviation.

## What to read first

1. `CLAUDE.md`: conventions (Δv = v_leader − v, Δt = 0.1 s, semi-implicit Euler, the margin and its sign limits, folder naming), cluster limits, the pre-push check.
2. `Docs/prereg.md`: the binding rules. Sections 3 to 9 define events, D, labels, splits, scoring, both pass rules, the baselines and the D̂ protocol you must implement.
3. `Docs/prereg_rationale.md`: why each choice was made, and the Decisions log (24 Nov entries 1 to 15).
3a. `Docs/prereg_amendment_1.md`: amendment 1 and its operational readings (binding for the amended analysis).
4. The data audits: `Docs/data_audit.md` (AstaZero) and `Docs/data_audit_<campaign>.md` for casale, cherasco, jrc_low_speed, vicolungo, zalazone and one_vehicle_multiple_drivers.
5. `Results/events/astazero/summary.md` and `Results/events/deviations.md` (registered).
6. `Results/events_v2/summary.md`, `Results/events_v2/astazero/summary.md` and `Results/events_v2/deviations.md` (amended).

## What is done

| Path | What |
| --- | --- |
| `Src/phantomjam/download.py` | Lists a campaign's JRC folder and downloads it file by file (standard library) |
| `Src/phantomjam/load_openacc.py` | AstaZero parser and pair-table builder (fixed 45-column layout) |
| `Src/phantomjam/load_campaign.py` | Pair tables for the other campaigns (variable layout), same rules plus a missing-value rule |
| `Src/phantomjam/audit_campaign.py` | Raw-file audit and the data-quality exclusion rules |
| `Src/phantomjam/splits.py` | Four split options, assigned per chunk |
| `Src/phantomjam/stats.py` | Speed SD, η grid, gap bands, sparse bins, near-equilibrium share |
| `Src/phantomjam/events.py` | Events, dips, D, labels, exclusion counts, Makridis comparison |
| `Src/phantomjam/event_figures.py` | Six random events per campaign (seed 0) |
| `Src/phantomjam/events_v2.py` | Amended analysis: A2 per-pair data quality, A1 event rule v2, same summaries plus counts per type and headway setting |
| `Src/phantomjam/event_figures_v2.py` | Six random v2 events per campaign (seed 0), each car's lowest point marked |
| `Src/phantomjam/evaluate.py` | `score()`: AUROC, balanced accuracy, grouped bootstrap (registered). `score_v2()` and `pass1_v2()`: A3 (amended) |
| `Configs/` | `data.toml`, `campaigns.toml`, `events.toml`, `events_v2.toml` (amendment 1), `stats.toml`, `eval.toml`, `baselines.toml`, `splits/*.toml` |
| `Tests/` | 47 synthetic-data tests, including known-D dips, a non-recovering dip, overlapping dips, an event crossing the ACC-max cut, held steps (v2), the per-pair quality rule and A3 scoring |
| `Checks/` | Numerical checks C1 to C7 (synthetic) |
| `Results/stats/` | AstaZero statistics and drop report; `<campaign>/audit.json` and `drop_report.json` |
| `Results/events/` | AstaZero event summaries, figures and deviations (registered analysis; never overwritten) |
| `Results/events_v2/` | Amended analysis: data quality per pair, summaries per campaign, figures, deviations |

### Campaigns

All seven openACC campaigns were downloaded (all under 500 MB) and audited. **Registered (prereg 1.2): only AstaZero passes the data-quality rules:**

| Campaign | Verdict | Why |
| --- | --- | --- |
| AstaZero | passes | 4 followers; gap-rate vs Δv r = 0.9998 |
| ZalaZONE | excluded | r = 0.940 (median pair 0.976; 26% of pairs ≥ 0.99) |
| Vicolungo | excluded | r = 0.36; some pairs negative (cars out of the listed order or IVS between the wrong cars) |
| JRC low speed | excluded | at most 2 followers; r = 0.988 |
| Cherasco | excluded | at most 2 followers; r = 0.62 |
| Casale | excluded | 1 follower |
| One vehicle, multiple drivers | excluded | one car, no gap |

**Amended (A2, per pair):** Casale (9 of 9 pairs), ZalaZONE (136 of 520; 1 file excluded for a pair at r < 0), JRC low speed (11 of 35) and Vicolungo (4 of 48; 4 files excluded) now pass; Cherasco has no pair at r ≥ 0.99; the one-vehicle campaign has no gap. But the unchanged pair-table rules keep 0% to 51% of the passing pairs' rows, so almost every event needs a dropped sample: **outside AstaZero there is one labelled pair** (Casale, grows). See `Results/events_v2/deviations.md`, V3.

### AstaZero events, registered analysis (`Results/events/astazero/summary.md`)

- 109 leader slowdowns: 58 recovering, 42 non-recovering, 9 truncated at the end of a file. The 4 Jul perturbations hold the low speed for 69 to 297 s, so all of them are non-recovering under the 60 s rule.
- 36 events after merging (7 merged events absorb 22 slowdowns; the longest window is 646 s); 3 need a dropped sample; **33 analysed, 132 pairs, all ACC-min** (22 training events, 11 test, none validation).
- Labels at 1.05: 123 grow, 2 die, 7 dead band. At 1.02: 127 / 2 / 3. At 1.00: 129 / 3 / 0. Test set: 44 grow, 0 die at every threshold.
- No human or ACC-max event exists. No type meets the small-type rule.
- Makridis comparison: 33 events against 39 or 102; growing pairs (D > 1) by position 33 / 31 / 33 / 32 against 39 / 22 / 31 / 23; 129 of 132 against 115 of 156.

### AstaZero events, amended analysis (`Results/events_v2/astazero/summary.md`)

- 109 slowdowns: 58 recovering (v1 windows), 40 non-recovering that hold the low speed (v2 windows, ending 20 s after the leader reaches it), 2 that do not hold, 9 truncated.
- 70 events after merging; **59 analysed, 236 pairs** (27 with v1 windows, 26 held, 6 merged from both; 10 need a dropped sample, 1 crosses the platoon4 cut). The 27 v1-window events reproduce the v1 D exactly; 6 v1 events merge with a following held step (V1).
- Every type now has events. Labels at 1.05 (grows / dies / dead band): human 5 / 18 / 5 (7 events), ACC-max 9 / 3 / 8 (5), ACC-min 151 / 2 / 35 (47).
- **Test set: 21 events, 84 pairs**: ACC-min 54 / 0 / 6 (15 events), human 4 / 9 / 3 (4), ACC-max 4 / 1 / 3 (2). Pooled, 62 grow and 10 die from 20 and 5 events: the pooled test set meets the small-type rule (wide interval); no single type does. Validation (platoon8): 4 events, 16 pairs.
- **Human labels caveat (V2):** with pairs whose follower minimum falls in the last 5 s of the window excluded, human is 2 / 5 / 2 and the pooled test set 59 grow, 4 die.

## Rebuild from a fresh clone

Python ≥ 3.11, plain venv, any OS. About 870 MB of downloads in total; AstaZero alone is 100 MB and is all you need for the analysis.

```bash
git clone <repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

# raw data (git-ignored), one campaign at a time; --list shows the files without downloading
python -m phantomjam.download --campaign astazero          # 13 files, 100 MB -> Data/raw/astazero
python -m phantomjam.download --campaign zalazone          # 77 files, 246 MB
python -m phantomjam.download --campaign vicolungo         # 15 files, 76 MB
python -m phantomjam.download --campaign cherasco          # 14 files, 70 MB
python -m phantomjam.download --campaign jrc_low_speed     # 27 files, 22 MB
python -m phantomjam.download --campaign casale            # 12 files, 12 MB
python -m phantomjam.download --campaign one_vehicle_multiple_drivers   # 441 files, 345 MB (slow: small files)
# or: python -m phantomjam.download --all

# pair tables and audits
python -m phantomjam.load_openacc                          # Data/processed/astazero/pairs.parquet, Results/stats/drop_report.json
python -m phantomjam.load_campaign --all                   # Data/processed/<campaign>/pairs.parquet, Results/stats/<campaign>/drop_report.json
python -m phantomjam.audit_campaign --all                  # Results/stats/<campaign>/audit.json, prints pass/fail
python -m phantomjam.splits                                # per-type row counts for every split
python -m phantomjam.stats                                 # Results/stats/stats.json

# events, registered analysis (AstaZero is the only passing campaign)
python -m phantomjam.events --campaign astazero            # Data/processed/astazero/{events,event_list,candidates}.parquet, Results/events/astazero/summary.*
python -m phantomjam.event_figures --campaign astazero     # Results/events/astazero/figures/

# events, amended analysis (amendment 1): every campaign that passes A2
python -m phantomjam.events_v2 --all                       # Data/processed/<campaign>/{events_v2,event_list_v2,candidates_v2}.parquet, Results/events_v2/
python -m phantomjam.event_figures_v2 --all                # Results/events_v2/<campaign>/figures/
pytest
```

## Pickup check

1. Rebuild as above (AstaZero is enough).
2. `pytest`: 47 tests pass.
3. `git status --porcelain Results/`: empty. The rebuilt `summary.json`, `summary.md`, `stats.json` and drop reports must match the committed ones byte for byte. Check in particular: registered, 33 analysed events, 132 pairs, labels at 1.05 of 123 grow, 2 die and 7 dead band, and a test set of 11 events and 44 pairs; amended, 59 analysed events, 236 pairs, 165 grow, 23 die and 48 dead band at 1.05, and a test set of 21 events and 84 pairs. (PNG figures may differ in bytes across matplotlib versions; the summaries may not.)
4. Run the pre-push size check in `CLAUDE.md`.

If any count differs, stop and find out why before building on it.

## Schemas

### Pair table (`Data/processed/<campaign>/pairs.parquet`; AstaZero 539,147 rows, 867 chunks)

| Column | Type | Meaning |
| --- | --- | --- |
| campaign | category | other campaigns only (the AstaZero table has no such column) |
| run_id | category | AstaZero `YYYY-MM-DD_platoonN`; others `YYYY-MM-DD_<file stem>` |
| file | category | source CSV name |
| date | category | `YYYY-MM-DD` |
| position | int8 | follower position, 2 to 5 in AstaZero (1 = platoon leader) |
| follower_vehicle, leader_vehicle | category | metadata spelling, e.g. `Tesla(Model3)` |
| controller_type | category | `human`, `ACC-min`, `ACC-max` (others also `ACC-mid`, `unknown`); per sample in other campaigns |
| t | float | s, file time rounded to 0.1 |
| v_lead, v | float | m/s, raw Doppler speed of the direct leader and the follower |
| gap | float | m, IVS(p−1), bumper to bumper |
| dv | float | m/s, v_lead − v |
| a | float | m/s², 11-sample Savitzky–Golay (order 2) derivative of v |
| x_lead | float | m, trapezoidal integral of v_lead from the file start (AstaZero) or stretch start (others) |
| x | float | m, x_lead − gap |
| chunk_id | str | `{run_id}_p{position}_c{NNN}`; 60 s chunks (60 to under 120 s with the merged tail) |

Rows are sorted by file, position and t. Chunks never cross a dropped sample.

### Event × pair table (`Data/processed/astazero/events.parquet`, 132 rows, one per (event_id, pair_id))

| Column | Meaning |
| --- | --- |
| campaign, run_id, file, date | where the event is |
| event_id | `{run_id}_e{NNN}`, numbered in time order within the run over all events (any status) |
| pair_id, position | follower position (they are equal); `score()` keys on (event_id, pair_id) |
| split | `train` / `val` / `test` under `by_run_time_blocks`, by whole window |
| t_fall, t_rec, window_start, window_end | s; window = [t_fall − 5, t_rec + 20] |
| n_merged | recovering slowdowns merged into the event |
| leader_depth | platoon leader's depth (m/s) |
| follower_vehicle, leader_vehicle, vehicle, setting, controller_type | `vehicle` = follower vehicle and `setting` = `min` / `max` / `none` are `score()`'s bootstrap strata |
| lead_start, lead_min, lead_depth | direct leader: start level, lowest speed in the dip window, depth |
| foll_start, foll_min, foll_depth, t_foll_min | the same for the follower, with the time of its minimum |
| D | foll_depth ÷ lead_depth; NaN if `no_label_reason` is set |
| no_label_reason | `leader_dip_below_floor` (direct leader dipped < 1 m/s) or `controller_change`; else null |
| scored | False if the follower's pre-fall mean speed is below 2 m/s or there is no D |
| foll_recovered, foll_min_in_last_5s | the non-recovering-follower flags of prereg 4.3 |
| v_prefall, h_prefall | follower mean speed and mean gap ÷ speed over the 5 s pre-fall window (baseline 2's h) |
| makridis_foll, makridis_lead, makridis_grows | Eq. 6 values per car and the pair verdict |
| ciuffo_linf_foll, ciuffo_linf_lead, ciuffo_ratio | L∞ per car and follower ÷ leader |
| label_105, label_102, label_100 | 1 grows, 0 dies, NaN dead band or no D |
| **label** | the primary label (label_105) where `scored`, else NaN; this is what `score()` uses |

**Amended (`events_v2.parquet`, 236 rows for AstaZero):** the same columns, with v2 event ids `{run_id}_v2e{NNN}`, plus `unit_id` (scoring unit: the event, or event + type for a mixed-type event, prereg 4.6), `t_arr` (the leader's first arrival within 0.5 m/s of its low speed, held events), `window_rule` (`v1_recovering`, `v2_hold` or `mixed`). For a v2 event `t_rec` is the last recovering member's recovery (NaN if none) and the window is [window_start, window_end] as stored. `event_list_v2.parquet` adds `member_rules`, `pairs_analysed` and `t_leader_min`; `candidates_v2.parquet` adds `t_arr`, `v_min`, `hold_observed_s` and the v2 `slowdown_status` (`recovering`, `non_recovering_held`, `non_recovering_no_hold`, `truncated`).

`event_list.parquet` has one row per event of any status (`analysed`, `needs_dropped_sample`, `truncated`, `split_boundary`), with `k_fall`, `t_hit`, `leader_level`, `window_s` and `leader_min`. `candidates.parquet` has one row per leader slowdown before merging (`recovering`, `non_recovering`, `truncated`).

## `score()`

```python
from phantomjam.evaluate import score
score(predictions, events, threshold=1.0, n_boot=1000, ci=0.95, seed=0,
      strata=("vehicle", "setting"), group_col="controller_type",
      pred_col="D_hat", label_col="label") -> pd.DataFrame
```

- `predictions`: one row per (event_id, pair_id) with `D_hat`. Every labelled pair needs one.
- `events`: `events.parquet` filtered to the split you score (for Pass 1, `split == "test"`).
- It returns one row per group (`overall` and each type present), with n_events, n_pairs, n_grow, n_die, n_excluded, auroc and auroc_lo/hi, bacc and bacc_lo/hi, and the number of valid resamples. With one class only, AUROC is NaN; that is the case for the primary test set now.
- Other campaigns: an event whose pairs differ in type must be split into one scoring unit per type (prereg 4.6). It does not arise in AstaZero.

## `score_v2()` and `pass1_v2()`: Pass 1 under amendment 1, A3 (amended analysis)

```python
from phantomjam.evaluate import score_v2, pass1_v2
res = score_v2(predictions, events, n_boot=1000, ci=0.95, seed=0, strata=("vehicle", "setting"),
               group_col="controller_type", pred_col="D_hat", target_col="D", label_col="label",
               unit_col="event_id")          # other campaigns: unit_col="unit_id"
verdict = pass1_v2(res.loc["overall"], {"b1": b1.loc["overall"], ..., "b5": b5.loc["overall"]})
```

- `events`: `events_v2.parquet` with `split == "test"` (AstaZero). The pairs used are those with `scored` and a measured D, **dead-band pairs included** (84 on the AstaZero test set).
- Returns per group (`overall` and each type): `spearman` with `spearman_lo/hi` (whole events resampled within vehicle × setting strata), `mae` with its interval, and `auroc`, `bacc` with intervals only where `auroc_reported` (the group's labelled pairs meet the small-type rule; on AstaZero v2 only the pooled test set does).
- `pass1_v2`: passed if the model's `spearman_lo` > 0 and its `spearman` is above every baseline's. It returns `passed = None` if a baseline's Spearman is undefined (V5.1: baseline 1 is constant within a type). The team settles V5 before any D̂ is seen.
- Report the registered `score()` on `events.parquet` too (it stays NaN: one class), labelled "registered analysis".

## `Configs/baselines.toml`

- `[common.dhat_model_based]`: **the D̂ protocol for baselines 3, 4, 5 and our model** (prereg 7.4). Pair mode: each follower is replayed alone against its recorded direct leader from the recorded state at window_start, with semi-implicit Euler at 0.1 s; speed is clipped at 0; non-positive gaps are counted. The simulated speed goes through the same start-level and dip rules (use `foll_start`'s window and the dip window [t_fall, window_end]). D̂ = simulated follower depth ÷ `lead_depth`. Deterministic for 3, 5 and our drift; mean over seeds 0 to 19 for baseline 4.
- Baseline 1: D̂ = 0.5 + p, where p is the training share of growing pairs of the type; the pooled share for a type with no training pairs.
- Baseline 2: score −h_prefall; cut h* on labelled training pairs; D̂ = h*/h.
- Baseline 3: IDM per type, rollout fit on training chunks, `differential_evolution` seed 0, δ = 4, bounds in the file.
- Baseline 4: baseline 3 plus AR(1) noise fitted by the Kalman likelihood (observation noise 0.02 m/s), 20 seeds.
- Under amendment 1 the same protocol applies with the v2 windows: start level over [window_start, t_fall), dip window [t_fall, window_end] from `events_v2.parquet`.
- Baseline 5: cf-stability v2.2.0 MLP, **one per controller type**, Adam with weight decay 0, published settings, six forced changes listed with reasons. Early stopping: ACC-min on platoon8; human and ACC-max on the last 15% in time of their own training data with a 60 s buffer, taken out of training.
- Any further change goes into the config, with its reason, before training, never after a score is seen.

## What Person 2 builds next

1. **`Docs/model_spec.md`** before any code: the drift (memoryless, no past accelerations, sign limits f_s ≥ 0, f_v ≤ 0, f_Δv ≥ 0), the AR(1) noise head with observation noise 0.02 m/s, the likelihood, the integrator, the training data (training split chunks), what "noise-free" means for Pass 1, and how the margin m = ½ f_v² − f_Δv f_v − f_s is read (never in the loss).
2. **The model** in `Src/phantomjam/`, trained on the training split only. Add torch to `requirements.txt` when training starts (pinned, as the rest).
3. **The five baselines** exactly as `Configs/baselines.toml` says, with a shared pair-mode replay function for D̂ so that every model-based predictor goes through the same code.
4. **Pass 1**: D̂ for every analysed event × pair, registered (`events.parquet`) and amended (`events_v2.parquet`). **Primary scoring is A3 with `score_v2()`** on the amended test set; the registered `score()` is reported as the registered analysis. Before any D̂ is seen, get the team's decisions on `Results/events_v2/deviations.md` V2 (human window) and V5 (constant baseline, within-type judging), and record them as deviations.

**The audit arms (Person 3) treat weight decay as a separate factor.** Any optimiser with weight decay (AdamW, or Adam with `weight_decay`) must be set to 0 in those arms unless the weight-decay factor is switched on. Keep weight decay as an explicit config setting in your model code, not a hidden default, so that Person 3 can switch it.

Person 3 runs the noise audit (Pass 2) on AstaZero ACC-min only: registered population 44 growing test pairs (v1); amended population 54 growing ACC-min test pairs (v2), reported as the amended analysis. Five training seeds per arm and level, "reads stable" = D̂ < 1.00 from the drift (prereg 7.2). Amendment 1 does not change Pass 2's rule.

## Cluster

Not used so far. If needed: account `courses`, QoS `course`, partition `rtx`, 1 GPU, 12 h, at most 2 running and 10 submitted, `gpu:1g.24gb` or `gpu:2g.48gb`, never h200. Raw data stays in /home; /scratch is purged. Job files go in `Jobs/slurm/`.

## Not done (by design)

- Nothing trained; no torch in the requirements yet.
- No GitHub settings or collaborators changed.
- Registered: no campaign other than AstaZero has events (none passes). Amended: other campaigns have events, but only one labelled pair survives the pair-table rules (V3).
- The human-window question (V2) is not resolved: changing the margin would be a second amendment made after v2 labels were seen.
