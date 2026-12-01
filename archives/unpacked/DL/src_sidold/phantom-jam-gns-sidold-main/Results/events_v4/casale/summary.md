# Event extraction summary: casale (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 0.75 m/s (A6), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/casale/events_v4.parquet` (git-ignored).

## Labels per controller type and headway setting (amended (3))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |

## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)

Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.

| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 1 | 1 | - | - | cap 1 | - | 0 | 0 | 1 / 0 / 0 | 1 / 0 / 0 |

## D distribution per type (pairs with D)

| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | ACC-min | 1 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 |
| test | ACC-min | 1 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 | 1.057 |

## Small-type rule (primary label, scored pairs; units = scoring units)

| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| test, pooled | 1 | 0 | 1 | 0 | no | no |
| test, ACC-min | 1 | 0 | 1 | 0 | no | no |
| test, pooled, low point in last 5 s excluded | 1 | 0 | 1 | 0 | no | no |
| test, pooled, W1-flagged pairs excluded | 1 | 0 | 1 | 0 | no | no |
| all pairs, pooled | 1 | 0 | 1 | 0 | no | no |
| all pairs, ACC-min | 1 | 0 | 1 | 0 | no | no |

## Label at 1.05: v3 to v4, per type

| Type | Changes (v3 -> v4: count) |
| --- | --- |
| ACC-min | grows->grows: 1 |

## Every pair whose 1.05 label differs from v3 (0)

| Event | Pos | Type | Split | D v3 | D v4 | v3 | v4 | W1-flagged in v3 | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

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
