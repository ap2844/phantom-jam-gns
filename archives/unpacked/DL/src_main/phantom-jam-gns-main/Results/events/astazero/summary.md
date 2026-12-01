# Event extraction summary: astazero

Produced by `python -m phantomjam.events` under `Docs/prereg.md`. Data: `Data/processed/astazero/events.parquet` (git-ignored).

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 58 |
| Slowdowns: non_recovering | 42 |
| Slowdowns: truncated | 9 |
| Events after merging recovering slowdowns | 36 |
| Events formed by merging (slowdowns absorbed) | 7 (22) |
| Longest event window (s) | 646.2 (2019-07-05_platoon1_e001) |
| Events: analysed | 33 |
| Events: needs_dropped_sample | 3 |
| **Analysed events** | **33** |
| Pairs in analysed events | 132 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| Pairs with D | 132 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 42 |
| Follower minimum in the last 5 s of the window | 0 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-min | test | 11 |
| ACC-min | train | 22 |

## Pairs per controller type, split and position

| Type | Split | pos 2 | pos 3 | pos 4 | pos 5 |
| --- | --- | --- | --- | --- | --- |
| ACC-min | test | 11 | 11 | 11 | 11 |
| ACC-min | train | 22 | 22 | 22 | 22 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 123, dies 2, dead band 7.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 44 | 0 | 0 |
| ACC-min | train | 79 | 2 | 7 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 32 | 0 | 1 |
| 3 | 31 | 2 | 0 |
| 4 | 31 | 0 | 2 |
| 5 | 29 | 0 | 4 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 127, dies 2, dead band 3.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 44 | 0 | 0 |
| ACC-min | train | 83 | 2 | 3 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 33 | 0 | 0 |
| 3 | 31 | 2 | 0 |
| 4 | 32 | 0 | 1 |
| 5 | 31 | 0 | 2 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 129, dies 3, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-min | test | 44 | 0 | 0 |
| ACC-min | train | 85 | 3 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 33 | 0 | 0 |
| 3 | 31 | 2 | 0 |
| 4 | 33 | 0 | 0 |
| 5 | 32 | 1 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-min | 44 | 0 | 11 | 0 | no | no |

## Comparison with Makridis et al. (2020)

Reference: 39 events (Table 3) or 102 (Table 2 sum); growing pairs by position 39/22/31/23, 115 of 156 pairs. Our analysed events: 33. Our event rule differs, so this is a sanity check.

| Set | Events | Pairs | Growth measure | Pos 2 | Pos 3 | Pos 4 | Pos 5 | Growing pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all pairs with D | 33 | 132 | D > 1.00 | 33 | 31 | 33 | 32 | 129 of 132 |
| all pairs with D | 33 | 132 | Eq. 6 | 33 | 32 | 31 | 30 | 126 of 132 |
| all pairs with D acc only | 33 | 132 | D > 1.00 | 33 | 31 | 33 | 32 | 129 of 132 |
| all pairs with D acc only | 33 | 132 | Eq. 6 | 33 | 32 | 31 | 30 | 126 of 132 |
| events with all four pairs | 33 | 132 | D > 1.00 | 33 | 31 | 33 | 32 | 129 of 132 |
| events with all four pairs | 33 | 132 | Eq. 6 | 33 | 32 | 31 | 30 | 126 of 132 |
| events with all four pairs acc only | 33 | 132 | D > 1.00 | 33 | 31 | 33 | 32 | 129 of 132 |
| events with all four pairs acc only | 33 | 132 | Eq. 6 | 33 | 32 | 31 | 30 | 126 of 132 |
