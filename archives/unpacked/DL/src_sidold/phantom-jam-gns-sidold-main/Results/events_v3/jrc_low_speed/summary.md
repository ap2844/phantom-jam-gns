# Event extraction summary: jrc_low_speed (amended analysis (2))

**Amended analysis (2)**, under Docs/prereg_amendment_2.md (commit 8c0e52e): A5 follower-driven dip window and A6 direct-leader floor 0.75 m/s, on the events of amendment 1 (same event ids). v1 (registered, `Results/events/`) and v2 (amendment 1, `Results/events_v2/`) are unchanged. Produced by `python -m phantomjam.events_v3`. Data: `Data/processed/jrc_low_speed/events_v3.parquet` (git-ignored). In every table below, "minimum in the last 5 s" is the A5 reading 6 flag (search ended without a rise, low point in its last 5 s).

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 24 |
| Files excluded whole (a pair with r < 0) | 0 |
| Files with at least one passing pair | 11 |
| Pairs (file x direct pair) | 35 |
| Pairs passing (r >= 0.99, file not excluded) | 11 |
| Pairs failing r >= 0.99 | 24 |
| Pairs in excluded files | 0 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 32 |
| Slowdowns: truncated | 9 |
| Events after merging (recovering and held slowdowns) | 19 |
| Events formed by merging (slowdowns absorbed) | 6 (13) |
| Longest event window (s) | 185.20000000000002 (2020-09-30_part23_v2e002) |
| Events: needs_dropped_sample | 18 |
| Events: truncated | 1 |
| **Analysed events** | **0** |
| Pairs in analysed events | 0 |
