# Event extraction summary: casale (amended analysis (2))

**Amended analysis (2)**, under Docs/prereg_amendment_2.md (commit 8c0e52e): A5 follower-driven dip window and A6 direct-leader floor 0.75 m/s, on the events of amendment 1 (same event ids). v1 (registered, `Results/events/`) and v2 (amendment 1, `Results/events_v2/`) are unchanged. Produced by `python -m phantomjam.events_v3`. Data: `Data/processed/casale/events_v3.parquet` (git-ignored). In every table below, "minimum in the last 5 s" is the A5 reading 6 flag (search ended without a rise, low point in its last 5 s).

## Labels per controller type and headway setting (amended (2))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |

### Small-type rule on the pooled test set (primary label, scored pairs)

| Set | Growing pairs | Dying pairs | Growing events | Dying events | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| pooled test | 1 | 0 | 1 | 0 | no | no |
| pooled test, low point in last 5 s excluded | 1 | 0 | 1 | 0 | no | no |

Pass 2 population (ACC-min test pairs labelled grows, amended (2)): 1 pairs from 1 events.

## A8: pairs removed by the direct-leader floor (v3 depths)

Pairs that would otherwise have a D (no controller change, no truncation) and whose direct leader dipped less than the floor.

| Floor | Total | By position | By type |
| --- | --- | --- | --- |
| 1.0 m/s (registered) | 0 | - | - |
| 0.75 m/s (A6, applied) | 0 | - | - |

## A8: truncation, search end and the low-point check, per type

Truncated: still falling at the end of the search (A5 reading 5). Low point in the last 5 s: search ended without a 0.5 m/s rise and the lowest speed falls in its last 5 s (A5 reading 6); v2 column: the same flag on the v2 window. Early stop: search stopped by a rise before the follower fell 0.5 m/s below its start level (descriptive only).

| Type | Pairs | Follower truncated | of which at missing data | Direct leader truncated | Search ended by rise / cap / data | Early stop | Low point in last 5 s, v3 | v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 1 | 0 | 0 | 0 | 1 / 0 / 0 | 0 | 0 | 0 |

## Label at 1.05: v2 to v3, per pair

| Type | Changes (v2 -> v3: count) |
| --- | --- |
| ACC-min | grows->grows: 1 |

## Deviation W1 (report only): searches stopped at an earlier rise

Flagged: the follower or its direct leader goes more than 0.5 m/s below its v3 dip before the cap. Labels at 1.05 (grows / dies / dead band) with and without flagged pairs; last column: pairs whose label under A5 read literally (stop test from t_fall) differs from v3.

| Set | Type | Pairs with D | Flagged | 1.05 | 1.05 without flagged | Literal reading differs |
| --- | --- | --- | --- | --- | --- | --- |
| all | ACC-min | 1 | 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 |
| test | ACC-min | 1 | 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 |

Pooled test set without flagged pairs: 1 growing pairs (1 events), 0 dying (0 events); meets the small-type rule: no.

Held events whose cap anchor t_arr' differs from A1's t_arr: 0 of 0.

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

## Counts per controller type, headway setting and split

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
