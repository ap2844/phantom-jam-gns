# Event extraction summary: uga_ev (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 1.5 m/s (A10), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/uga_ev/events_v4.parquet` (git-ignored).

## Labels per controller type and headway setting (amended (3))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 9 | 17 | 10 / 2 / 5 | 13 / 3 / 1 | 14 / 3 / 0 | 0 | 10 / 2 / 5 |
| ACC | min | 6 | 12 | 9 / 0 / 3 | 10 / 0 / 2 | 10 / 2 / 0 | 0 | 9 / 0 / 3 |
| human | none | 6 | 10 | 5 / 2 / 3 | 7 / 2 / 1 | 7 / 3 / 0 | 1 | 4 / 2 / 3 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 2 | 5 | 2 / 1 / 2 | 3 / 2 / 0 | 3 / 2 / 0 | 0 | 2 / 1 / 2 |
| ACC | min | 2 | 4 | 2 / 0 / 2 | 2 / 0 / 2 | 2 / 2 / 0 | 0 | 2 / 0 / 2 |
| human | none | 2 | 4 | 2 / 0 / 2 | 3 / 0 / 1 | 3 / 1 / 0 | 0 | 2 / 0 / 2 |

## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)

Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.

| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 17 | 17 | - | - | cap 11, next_slowdown 6 | - | 0 | 0 | 10 / 2 / 5 | 10 / 2 / 5 |
| ACC-min | 12 | 12 | - | - | next_slowdown 11, cap 1 | - | 0 | 0 | 9 / 0 / 3 | 9 / 0 / 3 |
| human | 10 | 10 | - | - | next_slowdown 5, cap 5 | - | 1 | 0 | 5 / 2 / 3 | 5 / 2 / 3 |

## D distribution per type (pairs with D)

| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | ACC-max | 17 | -0.226 | 0.956 | 1.027 | 1.083 | 1.180 | 1.337 | 1.363 |
| all | ACC-min | 12 | 0.987 | 1.003 | 1.056 | 1.197 | 1.349 | 1.446 | 1.494 |
| all | human | 10 | 0.634 | 0.819 | 0.994 | 1.123 | 1.279 | 1.457 | 2.325 |
| test | ACC-max | 5 | 0.949 | 0.954 | 0.961 | 1.042 | 1.083 | 1.172 | 1.231 |
| test | ACC-min | 4 | 0.987 | 0.990 | 0.996 | 1.085 | 1.209 | 1.279 | 1.326 |
| test | human | 4 | 0.984 | 0.996 | 1.013 | 1.121 | 1.235 | 1.262 | 1.281 |

## Small-type rule (primary label, scored pairs; units = scoring units)

| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| test, pooled | 6 | 1 | 6 | 1 | no | no |
| test, ACC-max | 2 | 1 | 2 | 1 | no | no |
| test, ACC-min | 2 | 0 | 2 | 0 | no | no |
| test, human | 2 | 0 | 2 | 0 | no | no |
| test, pooled, W1-flagged pairs excluded | 6 | 1 | 6 | 1 | no | no |
| all pairs, pooled | 24 | 4 | 18 | 4 | no | no |
| all pairs, ACC-max | 10 | 2 | 8 | 2 | no | no |
| all pairs, ACC-min | 9 | 0 | 6 | 0 | no | no |
| all pairs, human | 5 | 2 | 4 | 2 | no | no |

Report only (not the amended analysis): with no time-block split, events by status {'analysed': 33, 'needs_dropped_sample': 2}; 58 pairs, 58 with D; labels at 1.05 by type ACC-max 15 / 2 / 9; ACC-min 10 / 0 / 6; human 8 / 3 / 5.

Split (A10 reading 6, last 30% of each run, 60 s buffer): analysed events by split {'train': 15, 'test': 6}; events excluded at the cut (split boundary) 12.

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 10 |
| Files excluded whole (a pair with r < 0) | 0 |
| Files with at least one passing pair | 10 |
| Pairs (file x direct pair) | 28 |
| Pairs passing (r >= 0.99, file not excluded) | 19 |
| Pairs failing r >= 0.99 | 9 |
| Pairs in excluded files | 0 |

## Window rule of analysed events (A1)

| Window rule | Events |
| --- | --- |
| v1_recovering | 20 |
| v2_hold | 1 |

Mixed-type events split into scoring units: 0; scoring units: 21.

## Counts per controller type and headway setting

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | test | 2 | 5 | 5 | 2 / 1 / 2 | 3 / 2 / 0 | 3 / 2 / 0 | 0 | 2 / 1 / 2 |
| ACC | max | train | 7 | 12 | 12 | 8 / 1 / 3 | 10 / 1 / 1 | 11 / 1 / 0 | 0 | 8 / 1 / 3 |
| ACC | min | test | 2 | 4 | 4 | 2 / 0 / 2 | 2 / 0 / 2 | 2 / 2 / 0 | 0 | 2 / 0 / 2 |
| ACC | min | train | 4 | 8 | 8 | 7 / 0 / 1 | 8 / 0 / 0 | 8 / 0 / 0 | 0 | 7 / 0 / 1 |
| human | none | test | 2 | 4 | 4 | 2 / 0 / 2 | 3 / 0 / 1 | 3 / 1 / 0 | 0 | 2 / 0 / 2 |
| human | none | train | 4 | 6 | 6 | 3 / 2 / 1 | 4 / 2 / 0 | 4 / 2 / 0 | 1 | 2 / 2 / 1 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 26 |
| Slowdowns: non_recovering_held | 10 |
| Slowdowns: truncated | 10 |
| Slowdowns: non_recovering_no_hold | 1 |
| Events after merging (recovering and held slowdowns) | 35 |
| Events formed by merging (slowdowns absorbed) | 1 (1) |
| Longest event window (s) | 135.20000000000002 (2025-02-28_exp01_v2e001) |
| Events: analysed | 21 |
| Events: split_boundary | 12 |
| Events: needs_dropped_sample | 2 |
| **Analysed events** | **21** |
| Pairs in analysed events | 39 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| Pairs with D | 39 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 5 |
| Follower minimum in the last 5 s of the window | 1 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-max | test | 2 |
| ACC-max | train | 7 |
| ACC-min | test | 2 |
| ACC-min | train | 4 |
| human | test | 2 |
| human | train | 4 |

## Pairs per controller type, split and position

| Type | Split | pos 2 | pos 3 | pos 4 |
| --- | --- | --- | --- | --- |
| ACC-max | test | 2 | 2 | 1 |
| ACC-max | train | 7 | 3 | 2 |
| ACC-min | test | 2 | 1 | 1 |
| ACC-min | train | 4 | 2 | 2 |
| human | test | 2 | 2 | 0 |
| human | train | 2 | 4 | 0 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 24, dies 4, dead band 11.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 2 | 1 | 2 |
| ACC-max | train | 8 | 1 | 3 |
| ACC-min | test | 2 | 0 | 2 |
| ACC-min | train | 7 | 0 | 1 |
| human | test | 2 | 0 | 2 |
| human | train | 3 | 2 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 15 | 1 | 3 |
| 3 | 7 | 3 | 4 |
| 4 | 2 | 0 | 4 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 30, dies 5, dead band 4.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 3 | 2 | 0 |
| ACC-max | train | 10 | 1 | 1 |
| ACC-min | test | 2 | 0 | 2 |
| ACC-min | train | 8 | 0 | 0 |
| human | test | 3 | 0 | 1 |
| human | train | 4 | 2 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 18 | 1 | 0 |
| 3 | 8 | 3 | 3 |
| 4 | 4 | 1 | 1 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 31, dies 8, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 3 | 2 | 0 |
| ACC-max | train | 11 | 1 | 0 |
| ACC-min | test | 2 | 2 | 0 |
| ACC-min | train | 8 | 0 | 0 |
| human | test | 3 | 1 | 0 |
| human | train | 4 | 2 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 18 | 1 | 0 |
| 3 | 9 | 5 | 0 |
| 4 | 4 | 2 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 2 | 1 | 2 | 1 | no | no |
| ACC-min | 2 | 0 | 2 | 0 | no | no |
| human | 2 | 0 | 2 | 0 | no | no |
