# Event extraction results: amended analysis (2)

**Amended analysis (2)** under `Docs/prereg_amendment_2.md` (commit `8c0e52e`): follower-driven dip window (A5) and direct-leader floor 0.75 m/s (A6), on the events of amendment 1 (same event ids). The registered analysis (v1) is `Results/events/` and amendment 1 (v2) is `Results/events_v2/`. Both are unchanged.

Produced by `python -m phantomjam.events_v3 --all` and `python -m phantomjam.event_figures_v3 --all` (config `Configs/events_v3.toml`). Floor table: `cd Checks && python c8_dip_floor.py --out ../Results/events_v3/floor_check.md`.

- `summary.md`: all campaigns. v1, v2 and v3 side by side; labels per campaign, type and setting (all pairs and test set) at 1.05, 1.02 and 1.00; the small-type rule on the pooled test set; the A8 counts.
- `<campaign>/summary.md` and `summary.json`: as v2, plus the A8 counts (floor removals at 1 and 0.75 m/s per position and type, truncated pairs, the low-point check), v2 → v3 label changes and the W1 sensitivity.
- `<campaign>/figures/`: the v2 figure events plus three AstaZero human events (seed 0). Each car's v3 lowest point, the end of its search, the leader's arrival t_arr′ and the v2 window end are marked.
- `floor_check.md`: the c8 table behind A6.
- `deviations.md`: **read W1 before using any v3 label.**

The tables themselves are git-ignored: `Data/processed/<campaign>/events_v3.parquet` (one row per event × pair). It has the v2 columns plus `t_arr3`, `t_cap`, `foll_search_end`, `foll_end_reason` (rise / cap / data), `foll_still_falling`, `lead_still_falling`, `foll_early_stop`, the v2 values `D_v2`, `label_*_v2`, `no_label_reason_v2`, `lead_depth_v2` and `foll_min_in_last_5s_v2`, and the report-only W1 and W2 columns `foll_lower_before_cap`, `lead_lower_before_cap`, `lower_before_cap` and `D_a5_literal`. Also `event_list_v3.parquet` and `candidates_v3.parquet`.
