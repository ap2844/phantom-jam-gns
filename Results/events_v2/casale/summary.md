# Event extraction summary: casale (amended analysis)

**Amended analysis**, under Docs/prereg_amendment_1.md (commit f9df785) (A1 event rule v2, A2 data quality per pair). The registered analysis under `Docs/prereg.md` is in `Results/events/` and is unchanged. Produced by `python -m phantomjam.events_v2`. Data: `Data/processed/casale/events_v2.parquet` (git-ignored).

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 9 |
| Files excluded whole (a pair with r < 0) | 0 |
| Files with at least one passing pair | 9 |
| Pairs (file x direct pair) | 9 |
| Pairs passing (r >= 0.99, file not excluded) | 9 |
| Pairs failing r >= 0.99 | 0 |
| Pairs in excluded files | 0 |

## Window rule of analysed events (A1)

| Window rule | Events |
| --- | --- |
| mixed | 1 |

Mixed-type events split into scoring units: 0; scoring units: 1.

## Counts per controller type and headway setting

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | test | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 48 |
| Slowdowns: non_recovering_held | 6 |
| Slowdowns: truncated | 5 |
| Events after merging (recovering and held slowdowns) | 17 |
| Events formed by merging (slowdowns absorbed) | 10 (37) |
| Longest event window (s) | 427.70000000000005 (2020-10-27_part7_v2e002) |
| Events: needs_dropped_sample | 15 |
| Events: analysed | 1 |
| Events: truncated | 1 |
| **Analysed events** | **1** |
| Pairs in analysed events | 1 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| Pairs with D | 1 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 1 |
| Follower minimum in the last 5 s of the window | 0 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-min | test | 1 |

## Pairs per controller type, split and position

| Type | Split | pos 2 |
| --- | --- | --- |
| ACC-min | test | 1 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 1, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 1 | 0 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 1 | 0 | 0 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 1, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 1 | 0 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 1 | 0 | 0 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 1, dies 0, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 1 | 0 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 1 | 0 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 1 | 0 | 1 | 0 | no | no |
