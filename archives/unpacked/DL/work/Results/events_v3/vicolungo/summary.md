# Event extraction summary: vicolungo (amended analysis (2))

**Amended analysis (2)**, under Docs/prereg_amendment_2.md (commit 8c0e52e): A5 follower-driven dip window and A6 direct-leader floor 0.75 m/s, on the events of amendment 1 (same event ids). v1 (registered, `Results/events/`) and v2 (amendment 1, `Results/events_v2/`) are unchanged. Produced by `python -m phantomjam.events_v3`. Data: `Data/processed/vicolungo/events_v3.parquet` (git-ignored). In every table below, "minimum in the last 5 s" is the A5 reading 6 flag (search ended without a rise, low point in its last 5 s).

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 12 |
| Files excluded whole (a pair with r < 0) | 4 |
| Files with at least one passing pair | 2 |
| Pairs (file x direct pair) | 48 |
| Pairs passing (r >= 0.99, file not excluded) | 4 |
| Pairs failing r >= 0.99 | 28 |
| Pairs in excluded files | 16 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 5 |
| Slowdowns: truncated | 2 |
| Slowdowns: non_recovering_no_hold | 2 |
| Events after merging (recovering and held slowdowns) | 3 |
| Events formed by merging (slowdowns absorbed) | 2 (2) |
| Longest event window (s) | 144.20000000000002 (2019-02-28_JRC-VC_280219_part4_highway_v2e002) |
| Events: needs_dropped_sample | 3 |
| **Analysed events** | **0** |
| Pairs in analysed events | 0 |
