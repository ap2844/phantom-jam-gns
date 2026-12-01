# Event extraction results: amended analysis

**Amended analysis** under `Docs/prereg_amendment_1.md` (commit `f9df785`): event rule v2 (A1) and data quality per pair (A2). The registered analysis under `Docs/prereg.md` is `Results/events/` and is unchanged.

Produced by `python -m phantomjam.events_v2 --all` and `python -m phantomjam.event_figures_v2 --all` (config `Configs/events_v2.toml`).

- `summary.md`: all campaigns. Data quality per pair, events per campaign, labels per campaign, controller type and headway setting.
- `data_quality.json`: the A2 verdict for every file and pair.
- `<campaign>/summary.md` and `summary.json`: the counts of prereg section 9, plus counts per controller type and headway setting, and the prereg 4.3 sensitivity (pairs whose follower minimum falls in the last 5 s of the window excluded). AstaZero also has the Makridis comparison.
- `<campaign>/figures/`: up to six analysed events chosen at random (seed 0). Dots mark each car's lowest point in the dip window; the dashed line marks the leader's arrival at its low speed (held steps).
- `deviations.md`: what could not be applied as written, and what to know before scoring. **Read V2 before using any human label.**

The tables themselves are git-ignored: `Data/processed/<campaign>/events_v2.parquet` (one row per event × pair; same columns as v1 plus `unit_id`, `t_arr`, `window_rule`), `event_list_v2.parquet` and `candidates_v2.parquet`.
