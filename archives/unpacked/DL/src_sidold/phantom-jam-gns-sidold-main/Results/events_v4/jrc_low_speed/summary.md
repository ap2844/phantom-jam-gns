# Event extraction summary: jrc_low_speed (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 0.75 m/s (A6), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/jrc_low_speed/events_v4.parquet` (git-ignored).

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
