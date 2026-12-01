# Event extraction summary: zalazone (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 0.75 m/s (A6), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/zalazone/events_v4.parquet` (git-ignored).

## Labels per controller type and headway setting (amended (3))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 1 | 4 | 1 / 2 / 1 | 2 / 2 / 0 | 2 / 2 / 0 | 0 | 1 / 2 / 1 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 1 | 4 | 1 / 2 / 1 | 2 / 2 / 0 | 2 / 2 / 0 | 0 | 1 / 2 / 1 |

## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)

Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.

| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 4 | 4 | - | - | cap 4 | - | 0 | 0 | 1 / 2 / 1 | 1 / 2 / 1 |

## D distribution per type (pairs with D)

| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | ACC-max | 4 | 0.801 | 0.810 | 0.822 | 0.935 | 1.089 | 1.177 | 1.236 |
| test | ACC-max | 4 | 0.801 | 0.810 | 0.822 | 0.935 | 1.089 | 1.177 | 1.236 |

## Small-type rule (primary label, scored pairs; units = scoring units)

| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| test, pooled | 1 | 2 | 1 | 1 | no | no |
| test, ACC-max | 1 | 2 | 1 | 1 | no | no |
| test, pooled, low point in last 5 s excluded | 1 | 2 | 1 | 1 | no | no |
| test, pooled, W1-flagged pairs excluded | 1 | 2 | 1 | 1 | no | no |
| all pairs, pooled | 1 | 2 | 1 | 1 | no | no |
| all pairs, ACC-max | 1 | 2 | 1 | 1 | no | no |

## Label at 1.05: v3 to v4, per type

| Type | Changes (v3 -> v4: count) |
| --- | --- |
| ACC-max | dead_band->dead_band: 1, dies->dies: 1, grows->grows: 1, no_D->dies: 1 |

## Every pair whose 1.05 label differs from v3 (1)

| Event | Pos | Type | Split | D v3 | D v4 | v3 | v4 | W1-flagged in v3 | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2019-10-08_dynamic_part3_v2e001 | 9 | ACC-max | test | - | 0.829 | no_D | dies | yes | no D in v3 (leader_dip_below_floor); D under v4 |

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
| ACC | max | test | 1 | 4 | 4 | 1 / 2 / 1 | 2 / 2 / 0 | 2 / 2 / 0 | 0 | 1 / 2 / 1 |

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
| Pairs with D | 4 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 0 |
| Follower minimum in the last 5 s of the window | 0 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-max | test | 1 |

## Pairs per controller type, split and position

| Type | Split | pos 4 | pos 5 | pos 9 | pos 10 |
| --- | --- | --- | --- | --- | --- |
| ACC-max | test | 1 | 1 | 1 | 1 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 1, dies 2, dead band 1.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 1 | 2 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 4 | 0 | 0 | 1 |
| 5 | 1 | 0 | 0 |
| 9 | 0 | 1 | 0 |
| 10 | 0 | 1 | 0 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 2, dies 2, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 2 | 2 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 4 | 1 | 0 | 0 |
| 5 | 1 | 0 | 0 |
| 9 | 0 | 1 | 0 |
| 10 | 0 | 1 | 0 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 2, dies 2, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 2 | 2 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 4 | 1 | 0 | 0 |
| 5 | 1 | 0 | 0 |
| 9 | 0 | 1 | 0 |
| 10 | 0 | 1 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 1 | 2 | 1 | 1 | no | no |
