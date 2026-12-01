# Event extraction summary: astazero (amended analysis)

**Amended analysis**, under Docs/prereg_amendment_1.md (commit f9df785) (A1 event rule v2, A2 data quality per pair). The registered analysis under `Docs/prereg.md` is in `Results/events/` and is unchanged. Produced by `python -m phantomjam.events_v2`. Data: `Data/processed/astazero/events_v2.parquet` (git-ignored).

## Data quality per pair (A2)

| Count | n |
| --- | --- |
| Files | 10 |
| Files excluded whole (a pair with r < 0) | 0 |
| Files with at least one passing pair | 10 |
| Pairs (file x direct pair) | 40 |
| Pairs passing (r >= 0.99, file not excluded) | 40 |
| Pairs failing r >= 0.99 | 0 |
| Pairs in excluded files | 0 |

## Window rule of analysed events (A1)

| Window rule | Events |
| --- | --- |
| v1_recovering | 27 |
| v2_hold | 26 |
| mixed | 6 |

Mixed-type events split into scoring units: 0; scoring units: 59.

## Counts per controller type and headway setting

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | test | 2 | 8 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 2 | 3 / 1 / 2 |
| ACC | max | train | 3 | 12 | 12 | 5 / 2 / 5 | 7 / 3 / 2 | 7 / 5 / 0 | 2 | 4 / 2 / 4 |
| ACC | min | test | 15 | 60 | 60 | 54 / 0 / 6 | 57 / 0 / 3 | 59 / 1 / 0 | 0 | 54 / 0 / 6 |
| ACC | min | train | 28 | 112 | 112 | 88 / 2 / 22 | 99 / 4 / 9 | 101 / 11 / 0 | 6 | 84 / 2 / 20 |
| ACC | min | val | 4 | 16 | 16 | 9 / 0 / 7 | 13 / 0 / 3 | 13 / 3 / 0 | 0 | 9 / 0 / 7 |
| human | none | test | 4 | 16 | 16 | 4 / 9 / 3 | 5 / 10 / 1 | 6 / 10 / 0 | 9 | 2 / 3 / 2 |
| human | none | train | 3 | 12 | 12 | 1 / 9 / 2 | 2 / 9 / 1 | 3 / 9 / 0 | 10 | 0 / 2 / 0 |

## Leader slowdowns and events

| Count | n |
| --- | --- |
| Slowdowns: recovering | 58 |
| Slowdowns: non_recovering_held | 40 |
| Slowdowns: truncated | 9 |
| Slowdowns: non_recovering_no_hold | 2 |
| Events after merging (recovering and held slowdowns) | 70 |
| Events formed by merging (slowdowns absorbed) | 13 (28) |
| Longest event window (s) | 646.2 (2019-07-05_platoon1_v2e001) |
| Events: analysed | 59 |
| Events: needs_dropped_sample | 10 |
| Events: split_boundary | 1 |
| **Analysed events** | **59** |
| Pairs in analysed events | 236 |

## Pair exclusions and flags

| Count | n |
| --- | --- |
| Pairs with D | 236 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 160 |
| Follower minimum in the last 5 s of the window | 29 |

## Events per controller type and split

| Type | Split | Events |
| --- | --- | --- |
| ACC-max | test | 2 |
| ACC-max | train | 3 |
| ACC-min | test | 15 |
| ACC-min | train | 28 |
| ACC-min | val | 4 |
| human | test | 4 |
| human | train | 3 |

## Pairs per controller type, split and position

| Type | Split | pos 2 | pos 3 | pos 4 | pos 5 |
| --- | --- | --- | --- | --- | --- |
| ACC-max | test | 2 | 2 | 2 | 2 |
| ACC-max | train | 3 | 3 | 3 | 3 |
| ACC-min | test | 15 | 15 | 15 | 15 |
| ACC-min | train | 28 | 28 | 28 | 28 |
| ACC-min | val | 4 | 4 | 4 | 4 |
| human | test | 4 | 4 | 4 | 4 |
| human | train | 3 | 3 | 3 | 3 |

## Labels at threshold 1.05 (pairs with D)

Overall: grows 165, dies 23, dead band 48.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 1 | 3 |
| ACC-max | train | 5 | 2 | 5 |
| ACC-min | test | 54 | 0 | 6 |
| ACC-min | train | 88 | 2 | 22 |
| ACC-min | val | 9 | 0 | 7 |
| human | test | 4 | 9 | 3 |
| human | train | 1 | 9 | 2 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 35 | 4 | 20 |
| 3 | 44 | 7 | 8 |
| 4 | 41 | 7 | 11 |
| 5 | 45 | 5 | 9 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 187, dies 28, dead band 21.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 2 | 2 |
| ACC-max | train | 7 | 3 | 2 |
| ACC-min | test | 57 | 0 | 3 |
| ACC-min | train | 99 | 4 | 9 |
| ACC-min | val | 13 | 0 | 3 |
| human | test | 5 | 10 | 1 |
| human | train | 2 | 9 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 46 | 5 | 8 |
| 3 | 47 | 9 | 3 |
| 4 | 46 | 8 | 5 |
| 5 | 48 | 6 | 5 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 194, dies 42, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 5 | 3 | 0 |
| ACC-max | train | 7 | 5 | 0 |
| ACC-min | test | 59 | 1 | 0 |
| ACC-min | train | 101 | 11 | 0 |
| ACC-min | val | 13 | 3 | 0 |
| human | test | 6 | 10 | 0 |
| human | train | 3 | 9 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 48 | 11 | 0 |
| 3 | 48 | 11 | 0 |
| 4 | 48 | 11 | 0 |
| 5 | 50 | 9 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 4 | 1 | 2 | 1 | no | no |
| ACC-min | 54 | 0 | 15 | 0 | no | no |
| human | 4 | 9 | 3 | 4 | no | no |

## Comparison with Makridis et al. (2020)

Reference: 39 events (Table 3) or 102 (Table 2 sum); growing pairs by position 39/22/31/23, 115 of 156 pairs. Our analysed events: 59. Our event rule differs, so this is a sanity check.

| Set | Events | Pairs | Growth measure | Pos 2 | Pos 3 | Pos 4 | Pos 5 | Growing pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all pairs with D | 59 | 236 | D > 1.00 | 48 | 48 | 48 | 50 | 194 of 236 |
| all pairs with D | 59 | 236 | Eq. 6 | 57 | 50 | 50 | 52 | 209 of 236 |
| all pairs with D acc only | 52 | 208 | D > 1.00 | 46 | 46 | 45 | 48 | 185 of 208 |
| all pairs with D acc only | 52 | 208 | Eq. 6 | 52 | 48 | 46 | 51 | 197 of 208 |
| events with all four pairs | 59 | 236 | D > 1.00 | 48 | 48 | 48 | 50 | 194 of 236 |
| events with all four pairs | 59 | 236 | Eq. 6 | 57 | 50 | 50 | 52 | 209 of 236 |
| events with all four pairs acc only | 52 | 208 | D > 1.00 | 46 | 46 | 45 | 48 | 185 of 208 |
| events with all four pairs acc only | 52 | 208 | Eq. 6 | 52 | 48 | 46 | 51 | 197 of 208 |
