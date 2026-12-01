# Event extraction summary: carma1 (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 0.75 m/s (A10), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/carma1/events_v4.parquet` (git-ignored).

## Labels per controller type and headway setting (amended (3))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | 2 | 4 | 3 / 0 / 1 | 3 / 0 / 1 | 4 / 0 / 0 | 0 | 3 / 0 / 1 |
| CACC | none | 1 | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 1 / 0 | 0 | 0 / 0 / 1 |

### Test set

No test pair.

## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)

Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.

| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 4 | 4 | - | - | cap 4 | - | 0 | 0 | 3 / 0 / 1 | 3 / 0 / 1 |
| CACC | 1 | 1 | - | - | cap 1 | - | 0 | 0 | 0 / 0 / 1 | 0 / 0 / 1 |

## D distribution per type (pairs with D)

| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | ACC-min | 4 | 1.000 | 1.048 | 1.120 | 1.188 | 1.407 | 1.748 | 1.976 |
| all | CACC | 1 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 |

## Small-type rule (primary label, scored pairs; units = scoring units)

| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| test, pooled | 0 | 0 | 0 | 0 | no | no |
| test, pooled, W1-flagged pairs excluded | 0 | 0 | 0 | 0 | no | no |
| all pairs, pooled | 3 | 0 | 2 | 0 | no | no |
| all pairs, ACC-min | 3 | 0 | 2 | 0 | no | no |

Report only (not the amended analysis): with no time-block split, events by status {'analysed': 5, 'needs_dropped_sample': 2}; 8 pairs, 8 with D; labels at 1.05 by type ACC-min 5 / 0 / 1; CACC 0 / 0 / 2.

Split (A10 reading 6, last 30% of each run, 60 s buffer): analysed events by split {'train': 3}; events excluded at the cut (split boundary) 2.

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 16 |
| Files excluded whole (a pair with r < 0) | 4 |
| Files with at least one passing pair | 6 |
| Pairs (file x direct pair) | 55 |
| Pairs passing (r >= 0.99, file not excluded) | 10 |
| Pairs failing r >= 0.99 | 29 |
| Pairs in excluded files | 16 |

## Window rule of analysed events (A1)

| Window rule | Events |
| --- | --- |
| v2_hold | 2 |
| v1_recovering | 1 |

Mixed-type events split into scoring units: 0; scoring units: 3.

## Counts per controller type and headway setting

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | train | 2 | 4 | 4 | 3 / 0 / 1 | 3 / 0 / 1 | 4 / 0 / 0 | 0 | 3 / 0 / 1 |
| CACC | none | train | 1 | 1 | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 1 / 0 | 0 | 0 / 0 / 1 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: non_recovering_held | 6 |
| Slowdowns: truncated | 5 |
| Slowdowns: non_recovering_no_hold | 3 |
| Slowdowns: recovering | 1 |
| Events after merging (recovering and held slowdowns) | 7 |
| Events formed by merging (slowdowns absorbed) | 0 (0) |
| Longest event window (s) | 56.6 (2016-07-27_run_20160727_1627_v2e001) |
| Events: analysed | 3 |
| Events: split_boundary | 2 |
| Events: needs_dropped_sample | 2 |
| **Analysed events** | **3** |
| Pairs in analysed events | 5 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| Pairs with D | 5 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 3 |
| Follower minimum in the last 5 s of the window | 0 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-min | train | 2 |
| CACC | train | 1 |

## Pairs per controller type, split and position

| Type | Split | pos 2 | pos 3 |
| --- | --- | --- | --- |
| ACC-min | train | 2 | 2 |
| CACC | train | 0 | 1 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 3, dies 0, dead band 2.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | train | 3 | 0 | 1 |
| CACC | train | 0 | 0 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 2 | 0 | 0 |
| 3 | 1 | 0 | 2 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 3, dies 0, dead band 2.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | train | 3 | 0 | 1 |
| CACC | train | 0 | 0 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 2 | 0 | 0 |
| 3 | 1 | 0 | 2 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 4, dies 1, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | train | 4 | 0 | 0 |
| CACC | train | 0 | 1 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 2 | 0 | 0 |
| 3 | 2 | 1 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 0 | 0 | 0 | 0 | no | no |
| CACC | 0 | 0 | 0 | 0 | no | no |
