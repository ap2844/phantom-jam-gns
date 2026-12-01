# Event extraction summary: zalazone (amended analysis)

**Amended analysis**, under Docs/prereg_amendment_1.md (commit f9df785) (A1 event rule v2, A2 data quality per pair). The registered analysis under `Docs/prereg.md` is in `Results/events/` and is unchanged. Produced by `python -m phantomjam.events_v2`. Data: `Data/processed/zalazone/events_v2.parquet` (git-ignored).

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 73 |
| Files excluded whole (a pair with r < 0) | 1 |
| Files with at least one passing pair | 48 |
| Pairs (file x direct pair) | 520 |
| Pairs passing (r >= 0.99, file not excluded) | 136 |
| Pairs failing r >= 0.99 | 377 |
| Pairs in excluded files | 7 |

## Window rule of analysed events (A1)

| Window rule | Events |
| --- | --- |
| v1_recovering | 1 |

Mixed-type events split into scoring units: 0; scoring units: 1.

## Counts per controller type and headway setting

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | test | 1 | 4 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 53 |
| Slowdowns: truncated | 21 |
| Slowdowns: non_recovering_held | 8 |
| Events after merging (recovering and held slowdowns) | 52 |
| Events formed by merging (slowdowns absorbed) | 5 (9) |
| Longest event window (s) | 132.20000000000002 (2019-10-09_handling_part24_v2e002) |
| Events: needs_dropped_sample | 46 |
| Events: truncated | 5 |
| Events: analysed | 1 |
| **Analysed events** | **1** |
| Pairs in analysed events | 4 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| No D or label: leader_dip_below_floor | 4 |
| ... leader_dip_below_floor, position 4 | 1 |
| ... leader_dip_below_floor, position 5 | 1 |
| ... leader_dip_below_floor, position 9 | 1 |
| ... leader_dip_below_floor, position 10 | 1 |
| Pairs with D | 0 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 0 |
| Follower minimum in the last 5 s of the window | 2 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-max | test | 1 |

## Pairs per controller type, split and position

| Type | Split | pos 4 | pos 5 | pos 9 | pos 10 |
| --- | --- | --- | --- | --- | --- |
| ACC-max | test | 1 | 1 | 1 | 1 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 0, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 0, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 0, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 0 | 0 | 0 | 0 | no | no |
