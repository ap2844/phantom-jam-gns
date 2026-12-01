# Event extraction summary: cats_acc (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 1.5 m/s (A10), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/cats_acc/events_v4.parquet` (git-ignored).

No analysed event under A10. Report only (not the amended analysis): with no time-block split, events by status {'needs_dropped_sample': 9, 'truncated': 9, 'analysed': 8}; 11 pairs, 11 with D; labels at 1.05 by type ACC-max 1 / 0 / 0; ACC-mid 4 / 0 / 0; ACC-min 2 / 0 / 0; ACC-unknown 0 / 0 / 2; human 1 / 1 / 0.

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 24 |
| Files excluded whole (a pair with r < 0) | 0 |
| Files with at least one passing pair | 24 |
| Pairs (file x direct pair) | 65 |
| Pairs passing (r >= 0.99, file not excluded) | 54 |
| Pairs failing r >= 0.99 | 11 |
| Pairs in excluded files | 0 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 47 |
| Slowdowns: truncated | 32 |
| Slowdowns: non_recovering_held | 1 |
| Events after merging (recovering and held slowdowns) | 26 |
| Events formed by merging (slowdowns absorbed) | 12 (22) |
| Longest event window (s) | 366.20000000000005 (2020-04-26_test0501_33-40_v2e001) |
| Events: needs_dropped_sample | 9 |
| Events: truncated | 9 |
| Events: split_boundary | 8 |
| **Analysed events** | **0** |
| Pairs in analysed events | 0 |
