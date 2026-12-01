# Event extraction summary: astazero (amended analysis (2))

**Amended analysis (2)**, under Docs/prereg_amendment_2.md (commit 8c0e52e): A5 follower-driven dip window and A6 direct-leader floor 0.75 m/s, on the events of amendment 1 (same event ids). v1 (registered, `Results/events/`) and v2 (amendment 1, `Results/events_v2/`) are unchanged. Produced by `python -m phantomjam.events_v3`. Data: `Data/processed/astazero/events_v3.parquet` (git-ignored). In every table below, "minimum in the last 5 s" is the A5 reading 6 flag (search ended without a rise, low point in its last 5 s).

## Labels per controller type and headway setting (amended (2))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 5 | 20 | 8 / 5 / 7 | 10 / 7 / 3 | 11 / 9 / 0 | 0 | 8 / 5 / 7 |
| ACC | min | 47 | 188 | 151 / 6 / 31 | 165 / 7 / 16 | 171 / 17 / 0 | 0 | 151 / 6 / 31 |
| human | none | 7 | 26 | 6 / 14 / 6 | 7 / 16 / 3 | 9 / 17 / 0 | 0 | 6 / 14 / 6 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 2 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| ACC | min | 15 | 60 | 53 / 1 / 6 | 56 / 1 / 3 | 58 / 2 / 0 | 0 | 53 / 1 / 6 |
| human | none | 4 | 16 | 4 / 9 / 3 | 5 / 9 / 2 | 6 / 10 / 0 | 0 | 4 / 9 / 3 |

### Small-type rule on the pooled test set (primary label, scored pairs)

| Set | Growing pairs | Dying pairs | Growing events | Dying events | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| pooled test | 61 | 11 | 20 | 6 | yes | yes |
| pooled test, low point in last 5 s excluded | 61 | 11 | 20 | 6 | yes | yes |

Pass 2 population (ACC-min test pairs labelled grows, amended (2)): 53 pairs from 15 events.

platoon4 cut at 861.4 s: latest training search end 707.4; training searches into the 60 s buffer 0, past the cut 0.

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
| ACC-max | 20 | 0 | 0 | 0 | 20 / 0 / 0 | 0 | 0 | 4 |
| ACC-min | 188 | 0 | 0 | 0 | 188 / 0 / 0 | 0 | 0 | 6 |
| human | 28 | 1 | 0 | 1 | 27 / 1 / 0 | 0 | 1 | 19 |

## Label at 1.05: v2 to v3, per pair

| Type | Changes (v2 -> v3: count) |
| --- | --- |
| ACC-max | dead_band->dead_band: 7, dead_band->dies: 1, dies->dies: 3, grows->dies: 1, grows->grows: 8 |
| ACC-min | dead_band->dead_band: 29, dead_band->dies: 1, dead_band->grows: 5, dies->dies: 2, grows->dead_band: 2, grows->dies: 3, grows->grows: 146 |
| human | dead_band->dead_band: 3, dead_band->dies: 1, dead_band->grows: 1, dies->dead_band: 3, dies->dies: 13, dies->grows: 1, dies->no_D: 1, grows->grows: 4, grows->no_D: 1 |

## Deviation W1 (report only): searches stopped at an earlier rise

Flagged: the follower or its direct leader goes more than 0.5 m/s below its v3 dip before the cap. Labels at 1.05 (grows / dies / dead band) with and without flagged pairs; last column: pairs whose label under A5 read literally (stop test from t_fall) differs from v3.

| Set | Type | Pairs with D | Flagged | 1.05 | 1.05 without flagged | Literal reading differs |
| --- | --- | --- | --- | --- | --- | --- |
| all | ACC-max | 20 | 2 | 8 / 5 / 7 | 8 / 3 / 7 | 7 |
| all | ACC-min | 188 | 10 | 151 / 6 / 31 | 147 / 2 / 29 | 79 |
| all | human | 26 | 13 | 6 / 14 / 6 | 4 / 6 / 3 | 11 |
| test | ACC-max | 8 | 0 | 4 / 1 / 3 | 4 / 1 / 3 | 3 |
| test | ACC-min | 60 | 1 | 53 / 1 / 6 | 53 / 0 / 6 | 26 |
| test | human | 16 | 8 | 4 / 9 / 3 | 3 / 4 / 1 | 8 |

Pooled test set without flagged pairs: 60 growing pairs (19 events), 5 dying (3 events); meets the small-type rule: no.

Held events whose cap anchor t_arr' differs from A1's t_arr: 15 of 26.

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

## Counts per controller type, headway setting and split

Pairs with D; grows / dies / dead band at each threshold. Last two columns: pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 labels with those pairs excluded (prereg 4.3).

| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | test | 2 | 8 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| ACC | max | train | 3 | 12 | 12 | 4 / 4 / 4 | 6 / 5 / 1 | 6 / 6 / 0 | 0 | 4 / 4 / 4 |
| ACC | min | test | 15 | 60 | 60 | 53 / 1 / 6 | 56 / 1 / 3 | 58 / 2 / 0 | 0 | 53 / 1 / 6 |
| ACC | min | train | 28 | 112 | 112 | 89 / 5 / 18 | 96 / 6 / 10 | 100 / 12 / 0 | 0 | 89 / 5 / 18 |
| ACC | min | val | 4 | 16 | 16 | 9 / 0 / 7 | 13 / 0 / 3 | 13 / 3 / 0 | 0 | 9 / 0 / 7 |
| human | none | test | 4 | 16 | 16 | 4 / 9 / 3 | 5 / 9 / 2 | 6 / 10 / 0 | 0 | 4 / 9 / 3 |
| human | none | train | 3 | 12 | 10 | 2 / 5 / 3 | 2 / 7 / 1 | 3 / 7 / 0 | 0 | 2 / 5 / 3 |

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
| No D or label: follower_truncated | 1 |
| No D or label: direct_leader_truncated | 1 |
| ... direct_leader_truncated, position 4 | 1 |
| ... follower_truncated, position 3 | 1 |
| Pairs with D | 234 |
| Not scored: follower pre-fall speed below 2 m/s | 0 |
| Follower not back within 1 m/s by window end | 236 |
| Follower minimum in the last 5 s of the window | 1 |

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

Overall: grows 165, dies 25, dead band 44.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 1 | 3 |
| ACC-max | train | 4 | 4 | 4 |
| ACC-min | test | 53 | 1 | 6 |
| ACC-min | train | 89 | 5 | 18 |
| ACC-min | val | 9 | 0 | 7 |
| human | test | 4 | 9 | 3 |
| human | train | 2 | 5 | 3 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 37 | 5 | 17 |
| 3 | 44 | 7 | 7 |
| 4 | 40 | 5 | 13 |
| 5 | 44 | 8 | 7 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 182, dies 30, dead band 22.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 2 | 2 |
| ACC-max | train | 6 | 5 | 1 |
| ACC-min | test | 56 | 1 | 3 |
| ACC-min | train | 96 | 6 | 10 |
| ACC-min | val | 13 | 0 | 3 |
| human | test | 5 | 9 | 2 |
| human | train | 2 | 7 | 1 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 46 | 5 | 8 |
| 3 | 46 | 9 | 3 |
| 4 | 45 | 7 | 6 |
| 5 | 45 | 9 | 5 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 191, dies 43, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 5 | 3 | 0 |
| ACC-max | train | 6 | 6 | 0 |
| ACC-min | test | 58 | 2 | 0 |
| ACC-min | train | 100 | 12 | 0 |
| ACC-min | val | 13 | 3 | 0 |
| human | test | 6 | 10 | 0 |
| human | train | 3 | 7 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 50 | 9 | 0 |
| 3 | 46 | 12 | 0 |
| 4 | 48 | 10 | 0 |
| 5 | 47 | 12 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 4 | 1 | 2 | 1 | no | no |
| ACC-min | 53 | 1 | 15 | 1 | no | no |
| human | 4 | 9 | 3 | 4 | no | no |

## Comparison with Makridis et al. (2020)

Reference: 39 events (Table 3) or 102 (Table 2 sum); growing pairs by position 39/22/31/23, 115 of 156 pairs. Our analysed events: 59. Our event rule differs, so this is a sanity check.

| Set | Events | Pairs | Growth measure | Pos 2 | Pos 3 | Pos 4 | Pos 5 | Growing pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all pairs with D | 59 | 234 | D > 1.00 | 50 | 46 | 48 | 47 | 191 of 234 |
| all pairs with D | 59 | 234 | Eq. 6 | 56 | 50 | 49 | 50 | 205 of 234 |
| all pairs with D acc only | 52 | 208 | D > 1.00 | 48 | 45 | 45 | 44 | 182 of 208 |
| all pairs with D acc only | 52 | 208 | Eq. 6 | 52 | 48 | 46 | 46 | 192 of 208 |
| events with all four pairs | 58 | 232 | D > 1.00 | 50 | 46 | 48 | 47 | 191 of 232 |
| events with all four pairs | 58 | 232 | Eq. 6 | 56 | 50 | 49 | 49 | 204 of 232 |
| events with all four pairs acc only | 52 | 208 | D > 1.00 | 48 | 45 | 45 | 44 | 182 of 208 |
| events with all four pairs acc only | 52 | 208 | Eq. 6 | 52 | 48 | 46 | 46 | 192 of 208 |
