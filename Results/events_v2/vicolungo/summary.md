# Event extraction summary: vicolungo (amended analysis)

**Amended analysis**, under Docs/prereg_amendment_1.md (commit f9df785) (A1 event rule v2, A2 data quality per pair). The registered analysis under `Docs/prereg.md` is in `Results/events/` and is unchanged. Produced by `python -m phantomjam.events_v2`. Data: `Data/processed/vicolungo/events_v2.parquet` (git-ignored).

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
