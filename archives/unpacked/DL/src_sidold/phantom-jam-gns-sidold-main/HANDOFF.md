# HANDOFF to Person 2

## Person2 checkpoint -27Nov2026

Implementation source, mathematical tests and first training/replay evidence now exist.
Read STATE.md and TASKS.md for executed versus pending stages. HPC128tests passed;
frozen AstaZero reconstruction matched all expected counts. Source/model decisions:
Docs/model_spec.md, Docs/implementation_audit.md. Commands: Docs/reproduction.md.
Viva explanations: Docs/viva_notes.md. No frozen event/split/scoring code was changed.

First zero-noise seed0: Spearman.84275, event-bootstrap95%CI[.77205,.89888],
D-MAE.05334 on84held-out pairs,0failedpredictions,0nonpositivegaps. This single-seed
result does not establish Pass1 before all five baselines are compared.
Type/short-gap/IDM/IDM-AR1 have executed; cf-stabilityMLP is queued. The snapshot
preserves62completed early-stopped pilot models, including available zero controls.
Equal-budget repair requires100actualepochs for every controlled run, same bestval
selection plus fixed-final sensitivity. Old early-stop outputs are preserved;
full95model controlled grid and registered Pass2 remain pending.

Own-account Slurm jobs left running/queued at the user's requested stopping checkpoint:
17834originalpilotgrid;17837cfbaseline;17838fixedbudgetgrid;17839finalizer (after17837+17838).
Finalizer performs complete baseline comparisons, own conditional gap/speed residual
fits and historicalv1-v3 replays. Inspect logs before claiming these executed.
UGA download was attempted and blocked by cluster DNS for drive.google.com;
CATS ACC no usable events and CARMA no held-out test remain frozen audit facts.
The user subsequently authorized publishing this checkpoint to their GitHub fork.
Large data/checkpoints remain outside Git; the review PDF and figures are committed.
The progress PDF contains actual evidence and clearly marks unfinished requirements.

## Person 2: start here

Rebuild the AstaZero tables (from the repo root, venv active):
```
python -m phantomjam.download --campaign astazero
python -m phantomjam.load_openacc
python -m phantomjam.events_v4 --campaign astazero
```
Read: `Docs/prereg.md`, `Docs/prereg_amendment_1.md`, `Docs/prereg_amendment_2.md`, `Docs/prereg_amendment_3.md`, `Configs/baselines.toml`, `Results/events_v4/summary.md`, `Results/events_v4/sensitivity.md`.

Event table schema (`Data/processed/astazero/events_v4.parquet`, one row per event x follower pair):
- ids: `campaign`, `run_id`, `file`, `date`, `event_id`, `unit_id`, `pair_id`, `position`, `follower_vehicle`, `leader_vehicle`, `vehicle`, `controller_type`, `setting`
- split and window: `split` (train, val, test, excluded_boundary), `t_fall`, `t_rec`, `t_arr`, `t_arr3`, `t_cap`, `t_next_fall`, `window_rule`, `window_start`, `window_end`, `n_merged`
- depths: `leader_depth`, `lead_start`, `lead_min`, `lead_depth`, `foll_start`, `foll_min`, `foll_depth`, `t_foll_min`, `foll_search_end`, `foll_end_reason`
- target and labels: `D` = foll_depth / lead_depth, `label_105`, `label_102`, `label_100`, `label` (primary, scored pairs only), `scored`, `no_label_reason`
- flags: `foll_recovered`, `foll_min_in_last_5s`, `foll_still_falling`, `lead_still_falling`, `foll_lower_before_cap`, `lead_lower_before_cap`, `lower_before_cap`
- covariates and comparisons: `v_prefall`, `h_prefall`, `makridis_*`, `ciuffo_*`; `*_v3` columns repeat the v3 values

Everything else (events v1 to v3, other campaigns, new-dataset audits) is the audit trail. Keep it, but you don't need it.

Status, 24 Nov 2026. Person 1's work is done: repository, data audits of all seven openACC campaigns, pair tables, splits, statistics, `score()`, the pre-registration, event extraction, **amendment 1 and the amended event extraction (v2)**, **amendment 2 and events v3**, **amendment 3, four new datasets audited (three included) and events v4**, `score_v2()` and `pass1_v2()`. Nothing has been trained. You build the model and the five baselines and run Pass 1. **Pass 1 is scored under A3 (Spearman of D̂ against D) and judged on the pooled AstaZero test set only (A7, unchanged by amendment 3 A11), on the v4 D** (amended analysis (3)). v3 (amended (2)), v2 (amended) and the registered AUROC result (v1) are reported alongside. The new datasets are a secondary analysis only. **Amendment 3 (A12) freezes every event, window, dip, floor and label rule: anything later is a reported deviation.**

**Pre-registration time stamp:** commit `52e0b577ca847a54536715a8fdf4c21d2da8294e` ("pre-registration", 24 Nov 2026 00:11 +0300). It adds `Docs/prereg.md` alone. No event, dip, D or label existed on any campaign before it. `Docs/prereg.md` is never edited. Any change is a deviation recorded in `Results/events/deviations.md` (or a later deviations file) with its reason.

**Amendment 1 time stamp:** commit `f9df7858421cf7c75d29898be72c0e96b5826abd` ("prereg amendment 1", 24 Nov 2026 00:25 +0300). It adds `Docs/prereg_amendment_1.md` alone, after the v1 labels were seen and before any v2 event, D or label, and before any model or baseline prediction.

**Amendment 2 time stamp:** commit `8c0e52e5d23c810937be8fb8acab68703f7fc1e2` ("prereg amendment 2", 24 Nov 2026 06:30 +0300). It adds `Docs/prereg_amendment_2.md` alone, after the v2 labels were seen and before any v3 event table, D or label, and before any model or baseline prediction (no D̂ exists). The floor check it cites, `Checks/c8_dip_floor.py`, was committed just before it (commit `5d9639c`).

**Amendment 3 time stamp:** commit `79e9d06d1104fe45c316f3fd2e2ea3651e064797` ("prereg amendment 3", 24 Nov 2026 07:56 +0300). It adds `Docs/prereg_amendment_3.md` alone, after the v3 labels were seen on AstaZero and before any v4 event table, D or label, and before any model or baseline prediction. No event, D or label existed on the new datasets. The checks it cites were committed just before it: `Checks/c9_dip_rule.py` and its table (commit `46fe1dd`), and the new-dataset audits, noise and floors (commit `71549ec`).

**Read this first, before anything else:**
1. `Results/events/deviations.md`, item D1: under the registered rules the primary test set has 44 growing and 0 dying pairs, so the registered Pass 1 cannot be evaluated. It stays reported as the registered analysis.
2. `Docs/prereg_amendment_1.md`: the team's answer to D1. A1 event rule v2 (held slowdowns, depth on the deceleration phase), A2 data quality per pair, **A3 scoring (Spearman of D̂ against D, interval from resampling whole events; MAE; AUROC only where the small-type rule is met)**, A4 everything v2 is labelled "amended analysis".
3. `Results/events_v2/deviations.md`, V2 and V5: the human window was too short, and A3 left two scoring points open. **Both are settled by amendment 2.**
4. `Docs/prereg_amendment_2.md`: A5 follower-driven dip window (each follower's search ends at its first 0.5 m/s rise after the leader's arrival t_arr′, cap t_arr′ + 60 s), A6 direct-leader floor 0.75 m/s (from `Checks/c8_dip_floor.py`), **A7 Pass 1 judged on the pooled test set only**, A8 reporting. Read its operational readings, especially reading 3.
5. `Results/events_v3/deviations.md`, **W1 above all**: the 0.5 m/s rise sometimes ends a search at an early wobble before the car's lowest point (13 human, 2 ACC-max, 10 ACC-min pairs flagged). Without the flagged pairs, the pooled test set has 60 grow and 5 die from 19 and 3 events and no longer meets the small-type rule. Report every v3 score next to this sensitivity (column `lower_before_cap`).
6. `Docs/prereg_amendment_3.md`: **A9** dip = each follower's lowest speed over the capped search (rule R2, chosen by `Checks/c9_dip_rule.py`, table `Results/events_v4/c9_dip_rule.md`), ended before the next leader slowdown; **A10** new datasets UGA EV, CATS ACC and CARMA1 (CATS platooning excluded), their conversion, quality rules, floors and a time-block split per run, CACC its own type; **A11** Pass 1 judged on pooled AstaZero test, v4 D primary; new datasets secondary only; **A12** freeze. Reading 9 settles the D̂ point left open for v3 (in `Configs/baselines.toml`).
7. `Results/events_v4/deviations.md`, **X1 above all**: under v4 the pooled AstaZero test set has 63 growing and 7 dying pairs (20 and 4 units) and **does not meet the small-type rule**, so no AUROC is reported for it; Pass 1's Spearman is unaffected. The W1 check redone flags 0 pairs.

## What to read first

1. `CLAUDE.md`: conventions (Δv = v_leader − v, Δt = 0.1 s, semi-implicit Euler, the margin and its sign limits, folder naming), cluster limits, the pre-push check.
2. `Docs/prereg.md`: the binding rules. Sections 3 to 9 define events, D, labels, splits, scoring, both pass rules, the baselines and the D̂ protocol you must implement.
3. `Docs/prereg_rationale.md`: why each choice was made, and the Decisions log (24 Nov entries 1 to 15).
3a. `Docs/prereg_amendment_1.md`: amendment 1 and its operational readings (binding for the amended analysis).
3b. `Docs/prereg_amendment_2.md`: amendment 2 and its operational readings (binding for the amended analysis (2)).
4. The data audits: `Docs/data_audit.md` (AstaZero) and `Docs/data_audit_<campaign>.md` for casale, cherasco, jrc_low_speed, vicolungo, zalazone and one_vehicle_multiple_drivers.
5. `Results/events/astazero/summary.md` and `Results/events/deviations.md` (registered).
6. `Results/events_v2/summary.md`, `Results/events_v2/astazero/summary.md` and `Results/events_v2/deviations.md` (amended).
7. `Results/events_v3/summary.md`, `Results/events_v3/astazero/summary.md`, `Results/events_v3/floor_check.md` and `Results/events_v3/deviations.md` (amended (2)).
8. `Docs/data_audit_uga_ev.md`, `data_audit_cats_acc.md`, `data_audit_cats_platoon.md`, `data_audit_carma1.md` (new datasets, licences, what could not be confirmed).
9. `Results/events_v4/summary.md` (v1 to v4 side by side, Makridis comparison v1 to v4), `Results/events_v4/astazero/summary.md` (every pair whose label differs from v3 and why) and `Results/events_v4/deviations.md` (amended (3)).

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
| `Src/phantomjam/events_v3.py` | Amended analysis (2): A5 and A6 behind flags in `Configs/events_v3.toml` on the v2 events (same event ids), A8 counts, v2 values and W1/W2 diagnostics per pair. `car_dip()` is the A5 search for one speed series |
| `Src/phantomjam/event_figures_v3.py` | The v2 figure events plus three human events (seed 0), each car's v3 lowest point and search end marked |
| `Src/phantomjam/dip_rules.py` | Candidate dip rules R0 to R3 for one car (`car_dip_rule`) and one event (`measure_event_rule`); R0 is v3's rule, R2 is A9's |
| `Src/phantomjam/events_v4.py` | Amended analysis (3): A9 and A10 behind flags in `Configs/events_v4.toml`, on the v2 events (same ids) and the new datasets; v3 values, W1 check redone, label changes with reasons |
| `Src/phantomjam/event_figures_v4.py` | The five W1 example events and three human events of v3, two events per new dataset; v3 and v4 low points marked |
| `Src/phantomjam/download_external.py`, `load_external.py`, `noise_audit.py` | New datasets: download (GitHub, Google Drive, Socrata), conversion to the openACC generic layout, speed noise on steady stretches and leader-only slowdown counts |
| `Src/phantomjam/evaluate.py` | `score()`: AUROC, balanced accuracy, grouped bootstrap (registered). `score_v2()`: A3. `pass1_v2()`: A3 judged on the pooled test set only (A7) |
| `Configs/` | `data.toml`, `campaigns.toml`, `campaigns_external.toml` (new datasets, A10 tolerances), `datasets.toml` (sources and conversion), `events.toml`, `events_v2.toml` (amendment 1), `events_v3.toml` (amendment 2), `events_v4.toml` (amendment 3), `stats.toml`, `eval.toml`, `baselines.toml`, `splits/*.toml` |
| `Tests/` | 59 synthetic-data tests, including known-D dips, a non-recovering dip, overlapping dips, an event crossing the ACC-max cut, held steps (v2), the per-pair quality rule, A3 scoring, golden hashes proving v1 and v2 unchanged, the A5 search (slow follower, truncation, merged dip and step, missing data), the A6 floor and A7 judging |
| `Checks/` | Numerical checks C1 to C9 (synthetic; C8 is the A6 floor and, with `--datasets`, the A10 floors; C9 chose the A9 dip rule) |
| `Results/stats/` | AstaZero statistics and drop report; `<campaign>/audit.json` and `drop_report.json` |
| `Results/events/` | AstaZero event summaries, figures and deviations (registered analysis; never overwritten) |
| `Results/events_v2/` | Amended analysis: data quality per pair, summaries per campaign, figures, deviations |
| `Results/events_v3/` | Amended analysis (2): summaries per campaign, overview (v1, v2, v3 side by side), A8 counts, floor check, figures, deviations W1 to W5 |
| `Results/events_v4/` | Amended analysis (3): c9 table, per-dataset floors, summaries per campaign and dataset, overview (v1 to v4, Makridis v1 to v4), figures, deviations X1 to X6 |
| `Results/stats/<dataset>/` | New datasets: `audit.json`, `conversion.json`, `drop_report.json`, `noise.json` (also `Results/stats/astazero/noise.json` as the method's reference) |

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

### AstaZero events, amended analysis (2) (`Results/events_v3/astazero/summary.md`)

- The 59 v2 events and 236 pairs, same ids. 234 pairs have a D: one human follower is still falling at its cap (`2019-07-04_platoon3_v2e003`, position 3, training) and the pair behind it has no D for that reason. Neither floor (1 or 0.75 m/s) removes any AstaZero pair; the smallest direct-leader depth is 2.57 m/s.
- Labels at 1.05 (grows / dies / dead band): human 6 / 14 / 6, ACC-max 8 / 5 / 7, ACC-min 151 / 6 / 31; all 165 / 25 / 44.
- **Test set: 21 events, 84 scored pairs with D**: human 4 / 9 / 3, ACC-max 4 / 1 / 3, ACC-min 53 / 1 / 6; pooled 61 / 11 / 12. The pooled test set meets the small-type rule (61 grow from 20 events, 11 die from 6; wide interval); no single type does.
- **W1 caveat:** without the pairs flagged in W1 the pooled test set is 60 grow, 5 die (19 and 3 events) and fails the rule. 8 of the 14 human "dies" and 4 of the 6 ACC-min "dies" are flagged.
- The v2 low-point flag (19 of 28 human pairs) falls to 1 human pair under the new window (the truncated one).

### AstaZero events, amended analysis (3) (`Results/events_v4/astazero/summary.md`)

- The 59 v2 events and 236 pairs, same ids; 234 with D (the same truncated human follower and the pair behind it). No pair is under the 0.75 m/s floor.
- Labels at 1.05 (grows / dies / dead band): human 8 / 9 / 9, ACC-max 10 / 3 / 7, ACC-min 153 / 2 / 33; all 171 / 14 / 49.
- **Test set: 84 pairs with D**: human 5 / 6 / 5, ACC-max 4 / 1 / 3, ACC-min 54 / 0 / 6; pooled 63 / 7 / 14. **The pooled test set does not meet the small-type rule** (7 dying pairs from 4 units; X1). All pairs pooled meet it (171 grow from 56 units, 14 die from 11; wide interval).
- 20 pairs change their 1.05 label from v3, every one because a v3 search stopped at an early rise (19 W1-flagged); the list with reasons is in the summary. W1 check redone: 0 flagged. 64 ACC-min searches end at the next leader slowdown (A9 reading 3).
- Pass 2 population (ACC-min test pairs labelled grows): v1 44, v2 54, v3 53, **v4 54**.
- Makridis comparison (all pairs with D, D > 1): v4 198 of 234 (by position 50 / 48 / 49 / 51), Eq. 6 214 of 234, against Makridis 115 of 156 (39 / 22 / 31 / 23). v1 129 of 132, v2 194 of 236, v3 191 of 234. Table: `Results/events_v4/summary.md`.

### New datasets (amendment 3, A10; secondary analysis)

| Dataset | Verdict | Floor | Analysed events | Pairs with D | 1.05 all (test) |
| --- | --- | --- | --- | --- | --- |
| UGA EV platoon (`uga_ev`) | included | 1.5 m/s | 21 (15 train, 6 test) | 39 | 24 / 4 / 11 (6 / 1 / 6) |
| CATS ACC (`cats_acc`) | included | 1.5 m/s | 0 (X3) | 0 | – |
| CARMA1 CACC/ACC (`carma1`) | included | 0.75 m/s | 3 (all train) | 5 (ACC-min 4, CACC 1) | 3 / 0 / 2 (none) |
| CATS AV platooning (`cats_platoon`) | **excluded**: floor 3.0 m/s, 4 of 9 leader slowdowns clear it; none in a sheet with a direct pair | – | – | – | – |

No new set meets the small-type rule, so no AUROC is reported for any of them (A11). With no time-block split (report only, X3 and X4): UGA 58, CATS ACC 11, CARMA1 8 pairs with D.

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

# events, amended analysis (2) (amendment 2): same campaigns
python -m phantomjam.events_v3 --all                       # Data/processed/<campaign>/{events_v3,event_list_v3,candidates_v3}.parquet, Results/events_v3/
python -m phantomjam.event_figures_v3 --all                # Results/events_v3/<campaign>/figures/
cd Checks && python c8_dip_floor.py --out ../Results/events_v3/floor_check.md && cd ..

# new datasets (amendment 3, A10): about 400 MB (CARMA1 is a 143-column subset, 372 MB)
python -m phantomjam.download_external --all               # Data/raw/{uga_ev,cats_acc,cats_platoon,carma1}
python -m phantomjam.load_external --all                   # Data/processed/<name>/converted/, Results/stats/<name>/conversion.json
python -m phantomjam.audit_campaign --campaigns Configs/campaigns_external.toml --all
python -m phantomjam.load_campaign --campaigns Configs/campaigns_external.toml --all
python -m phantomjam.noise_audit --campaigns Configs/campaigns_external.toml --all
python -m phantomjam.noise_audit --campaign astazero
cd Checks && python c8_dip_floor.py --datasets uga_ev cats_acc cats_platoon carma1 --out ../Results/events_v4/floor_check.md && cd ..

# events, amended analysis (3) (amendment 3)
python -m phantomjam.events_v4 --all                       # Data/processed/<campaign>/{events_v4,event_list_v4,candidates_v4}.parquet, Results/events_v4/
python -m phantomjam.event_figures_v4 --all                # Results/events_v4/<campaign>/figures/
cd Checks && python c9_dip_rule.py --out ../Results/events_v4/c9_dip_rule.md && cd ..   # about 15 minutes
pytest
```

## Pickup check

1. Rebuild as above (AstaZero is enough).
2. `pytest`: 80 tests pass.
3. `git status --porcelain Results/`: empty. The rebuilt `summary.json`, `summary.md`, `stats.json` and drop reports must match the committed ones byte for byte. Check in particular: registered, 33 analysed events, 132 pairs, labels at 1.05 of 123 grow, 2 die and 7 dead band, and a test set of 11 events and 44 pairs; amended, 59 analysed events, 236 pairs, 165 grow, 23 die and 48 dead band at 1.05, and a test set of 21 events and 84 pairs; amended (2), 59 events, 236 pairs, 234 with D, 165 grow, 25 die and 44 dead band at 1.05, and a test set of 61 grow, 11 die and 12 dead band; amended (3), 59 events, 236 pairs, 234 with D, 171 grow, 14 die and 49 dead band at 1.05, and a test set of 63 grow, 7 die and 14 dead band. (PNG figures may differ in bytes across matplotlib versions; the summaries may not.)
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

**Amended (2) (`events_v3.parquet`, 236 rows for AstaZero):** the v2 columns and ids, with the dip columns (`lead_*`, `foll_*`, `t_foll_min`, `D`, labels, `scored`, flags, Makridis, Ciuffo) measured under A5 and A6. `no_label_reason` can also be `follower_truncated` or `direct_leader_truncated`. Added: `t_arr3`, `t_cap`, `foll_search_end`, `foll_end_reason` (`rise` / `cap` / `data`), `foll_still_falling`, `lead_still_falling`, `foll_early_stop`; the v2 values `D_v2`, `label_105_v2`, `label_102_v2`, `label_100_v2`, `no_label_reason_v2`, `lead_depth_v2`, `foll_min_in_last_5s_v2`; and the report-only `foll_lower_before_cap`, `lead_lower_before_cap`, `lower_before_cap` (W1) and `D_a5_literal` (W2).

`event_list.parquet` has one row per event of any status (`analysed`, `needs_dropped_sample`, `truncated`, `split_boundary`), with `k_fall`, `t_hit`, `leader_level`, `window_s` and `leader_min`. `candidates.parquet` has one row per leader slowdown before merging (`recovering`, `non_recovering`, `truncated`).

**Amended (3) (`events_v4.parquet`; AstaZero 236 rows, also for every new dataset):** the v3 dip columns measured under A9 (`foll_end_reason` is `cap`, `data` or `next_slowdown`), plus `t_next_fall` (the next leader slowdown's fall start), the W1 check redone (`foll_lower_before_cap`, `lead_lower_before_cap`, `lower_before_cap`: how far each car goes below its v4 dip before the cap), and for openACC campaigns the v3 values `D_v3`, `label_105_v3`, `label_102_v3`, `label_100_v3`, `no_label_reason_v3`, `foll_depth_v3`, `lead_depth_v3`, `foll_min_v3`, `lead_min_v3`, `foll_end_reason_v3`, `lower_before_cap_v3`, `foll_search_end_v3`. New datasets: controller types include `ACC-unknown` (CATS) and `CACC` (CARMA1, family `CACC`, never pooled with ACC); `split` is the A10 time block of each run.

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

## `score_v2()` and `pass1_v2()`: Pass 1 under A3, judged pooled only (A7)

```python
from phantomjam.evaluate import score_v2, pass1_v2
res = score_v2(predictions, events, n_boot=1000, ci=0.95, seed=0, strata=("vehicle", "setting"),
               group_col="controller_type", pred_col="D_hat", target_col="D", label_col="label",
               unit_col="event_id")          # other campaigns: unit_col="unit_id"
verdict = pass1_v2(res, {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5})   # full score_v2 tables
```

- **What you receive for Pass 1:** `events_v4.parquet` with `split == "test"` (AstaZero), the primary amended (3) target. Also `events_v3.parquet` (amended (2)), `events_v2.parquet` (amended) and `events.parquet` (registered), reported alongside. Each set uses the pairs with `scored` and a measured D, **dead-band pairs included**: 84 on the v3 and v2 test sets.
- Returns per group (`overall` and each type): `spearman` with `spearman_lo/hi` (whole events resampled within vehicle × setting strata), `mae` with its interval, and `auroc`, `bacc` with intervals only where `auroc_reported` (the group's labelled pairs meet the small-type rule; on AstaZero v2 and v3 only the pooled test set does).
- `pass1_v2` (A7): **judged on the `overall` row only.** Passed if the model's `spearman_lo` > 0 and its `spearman` is above each baseline's pooled `spearman`. Given full tables, it also returns `within_type`: each type's values with `judged = False`, and each baseline's within-type Spearman, `"undefined"` for a constant baseline (baseline 1). `passed = None` only if a baseline's *pooled* Spearman is undefined.
- Report four scores: Pass 1 v2 on v4 D (primary, amended (3)), the same on v3 D (amended (2), next to its W1 sensitivity: `lower_before_cap` pairs left out) and on v2 D (amended), and the registered `score()` on `events.parquet` (registered analysis; it stays NaN, one class). Under v4 the pooled test set does not meet the small-type rule, so `score_v2` reports no AUROC for it (X1).
- New datasets (A11, secondary): score each dataset's test split per type, CACC separately, with `unit_col="unit_id"`; AUROC only where a set meets the small-type rule (none does now). Never pooled with AstaZero.

## `Configs/baselines.toml`

- `[common.dhat_model_based]`: **the D̂ protocol for baselines 3, 4, 5 and our model** (prereg 7.4). Pair mode: each follower is replayed alone against its recorded direct leader from the recorded state at window_start, with semi-implicit Euler at 0.1 s; speed is clipped at 0; non-positive gaps are counted. The simulated speed goes through the same start-level and dip rules (use `foll_start`'s window and the dip window [t_fall, window_end]). D̂ = simulated follower depth ÷ `lead_depth`. Deterministic for 3, 5 and our drift; mean over seeds 0 to 19 for baseline 4.
- Baseline 1: D̂ = 0.5 + p, where p is the training share of growing pairs of the type; the pooled share for a type with no training pairs.
- Baseline 2: score −h_prefall; cut h* on labelled training pairs; D̂ = h*/h.
- Baseline 3: IDM per type, rollout fit on training chunks, `differential_evolution` seed 0, δ = 4, bounds in the file.
- Baseline 4: baseline 3 plus AR(1) noise fitted by the Kalman likelihood (observation noise 0.02 m/s), 20 seeds.
- Under amendment 1 the same protocol applies with the v2 windows: start level over [window_start, t_fall), dip window [t_fall, window_end] from `events_v2.parquet`.
- **Under amendment 3 (v4, primary):** the simulated follower speed goes through `phantomjam.dip_rules.car_dip_rule` with rule `"R2"`: start level over [window_start, t_fall), dip = lowest simulated speed from t_fall to the recorded `foll_search_end` of `events_v4.parquet`; D̂ = simulated depth ÷ recorded `lead_depth`; a simulated speed still falling at the end keeps its lowest speed (D̂ never truncated; count the cases). Settled in A9 reading 9 and written in `Configs/baselines.toml` (`dip_amended_3`, `dhat_amended_3`, `still_falling_amended_3`).
- **Under amendment 2 (v3, reported alongside),** "exactly the window and depth rules" means the A5 search on the simulated speed. Start level over [window_start, t_fall); the search runs from t_fall, with the stop test from `t_arr3` (first 0.5 m/s rise above the lowest speed since `t_arr3`) and the cap `t_cap`. Use `phantomjam.events_v3.car_dip` on the simulated series so the rule is the same code. D̂ = simulated depth ÷ the recorded `lead_depth` of `events_v3.parquet`. Replay the follower up to `t_cap` (or the last recorded sample before it), not just to window_end. **Open before any D̂ (not in the amendment):** what D̂ is when the *simulated* speed is still falling at the cap (a label rule, not a prediction rule). Suggestion: use its lowest speed at the cap and count the cases. Record the choice in `Configs/baselines.toml` before any D̂ exists.
- Baseline 5: cf-stability v2.2.0 MLP, **one per controller type**, Adam with weight decay 0, published settings, six forced changes listed with reasons. Early stopping: ACC-min on platoon8; human and ACC-max on the last 15% in time of their own training data with a 60 s buffer, taken out of training.
- Any further change goes into the config, with its reason, before training, never after a score is seen.

## What Person 2 builds next

1. **`Docs/model_spec.md`** before any code: the drift (memoryless, no past accelerations, sign limits f_s ≥ 0, f_v ≤ 0, f_Δv ≥ 0), the AR(1) noise head with observation noise 0.02 m/s, the likelihood, the integrator, the training data (training split chunks), what "noise-free" means for Pass 1, and how the margin m = ½ f_v² − f_Δv f_v − f_s is read (never in the loss).
2. **The model** in `Src/phantomjam/`, trained on the training split only. Add torch to `requirements.txt` when training starts (pinned, as the rest).
3. **The five baselines** exactly as `Configs/baselines.toml` says, with a shared pair-mode replay function for D̂ so that every model-based predictor goes through the same code.
4. **Pass 1**: D̂ for every analysed event × pair, registered (`events.parquet`), amended (`events_v2.parquet`), amended (2) (`events_v3.parquet`) and amended (3) (`events_v4.parquet`, primary). **Primary scoring is A3 with `score_v2()` on the v4 test set, judged on the pooled AstaZero test set only by `pass1_v2()` (A7, A11)**; within-type numbers are reported, not judged. v3, v2 and the registered `score()` are reported alongside. The new datasets get D̂ too, as a secondary analysis (A11). **Amendment 3 freezes the rules (A12)**: anything new is a deviation, recorded with its reason in `Results/events_v4/deviations.md`.

**The audit arms (Person 3) treat weight decay as a separate factor.** Any optimiser with weight decay (AdamW, or Adam with `weight_decay`) must be set to 0 in those arms unless the weight-decay factor is switched on. Keep weight decay as an explicit config setting in your model code, not a hidden default, so that Person 3 can switch it.

Person 3 runs the noise audit (Pass 2) on AstaZero ACC-min only: registered population 44 growing test pairs (v1); amended population 54 (v2); amended (2) population 53 (v3; the pair lost is `2019-07-05_platoon1_v2e003` position 5, a W1 pair); **amended (3) population 54 (v4, primary; that pair is back).** The new datasets are never used for Pass 2. Five training seeds per arm and level, "reads stable" = D̂ < 1.00 from the drift (prereg 7.2), with D̂ measured by the same rule as the population's labels. Neither amendment changes Pass 2's rule.

## Cluster

Not used so far. If needed: account `courses`, QoS `course`, partition `rtx`, 1 GPU, 12 h, at most 2 running and 10 submitted, `gpu:1g.24gb` or `gpu:2g.48gb`, never h200. Raw data stays in /home; /scratch is purged. Job files go in `Jobs/slurm/`.

## Not done (by design)

- Nothing trained; no torch in the requirements yet.
- No GitHub settings or collaborators changed.
- Registered: no campaign other than AstaZero has events (none passes). Amended: other campaigns have events, but only one labelled pair survives the pair-table rules (V3).
- The human-window question (V2) was answered by amendment 2 (A5). Its stop rule's weakness (W1) was fixed by amendment 3 (A9, chosen on synthetic data by `Checks/c9_dip_rule.py`). **Amendment 3 is the last: A12 freezes the rules.**
- New datasets: no licence text could be confirmed for the UGA data (repository MIT, article CC BY 4.0); the CATS README names CC BY-SA 4.0 but links CC BY-NC 4.0; CARMA1 is CC BY-SA 3.0. Data are never committed. Unconfirmed items are listed in each `Docs/data_audit_<name>.md`.
