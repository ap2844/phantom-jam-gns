# Event extraction summary: astazero (amended analysis (3))

**Amended analysis (3)**, under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 (lowest speed over the capped search, ended before the next leader slowdown), direct-leader floor 0.75 m/s (A6), on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by `python -m phantomjam.events_v4`. Data: `Data/processed/astazero/events_v4.parquet` (git-ignored).

## Labels per controller type and headway setting (amended (3))

Pairs with D; grows / dies / dead band.

### All pairs

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 5 | 20 | 10 / 3 / 7 | 11 / 6 / 3 | 12 / 8 / 0 | 0 | 10 / 3 / 7 |
| ACC | min | 47 | 188 | 153 / 2 / 33 | 168 / 3 / 17 | 176 / 12 / 0 | 2 | 151 / 2 / 33 |
| human | none | 7 | 26 | 8 / 9 / 9 | 9 / 13 / 4 | 10 / 16 / 0 | 1 | 7 / 9 / 9 |

### Test set

| family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC | max | 2 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| ACC | min | 15 | 60 | 54 / 0 / 6 | 57 / 0 / 3 | 60 / 0 / 0 | 0 | 54 / 0 / 6 |
| human | none | 4 | 16 | 5 / 6 / 5 | 6 / 8 / 2 | 6 / 10 / 0 | 1 | 4 / 6 / 5 |

## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)

Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.

| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 20 | 20 | - | - | cap 20 | - | 0 | 0 | 10 / 3 / 7 | 10 / 3 / 7 |
| ACC-min | 188 | 188 | - | - | cap 124, next_slowdown 64 | - | 2 | 0 | 153 / 2 / 33 | 153 / 2 / 33 |
| human | 28 | 26 | follower_truncated: 1, direct_leader_truncated: 1 | - | cap 27, data 1 | cap 1 | 2 | 0 | 8 / 9 / 9 | 8 / 9 / 9 |

## D distribution per type (pairs with D)

| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | ACC-max | 20 | 0.895 | 0.943 | 0.978 | 1.048 | 1.108 | 1.175 | 1.234 |
| all | ACC-min | 188 | 0.910 | 1.013 | 1.071 | 1.134 | 1.202 | 1.295 | 1.594 |
| all | human | 26 | 0.814 | 0.910 | 0.925 | 0.977 | 1.067 | 1.091 | 1.110 |
| test | ACC-max | 8 | 0.945 | 0.956 | 0.978 | 1.028 | 1.128 | 1.190 | 1.234 |
| test | ACC-min | 60 | 1.001 | 1.053 | 1.099 | 1.135 | 1.197 | 1.270 | 1.371 |
| test | human | 16 | 0.891 | 0.910 | 0.922 | 0.968 | 1.062 | 1.083 | 1.110 |

## Small-type rule (primary label, scored pairs; units = scoring units)

| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| test, pooled | 63 | 7 | 20 | 4 | no | no |
| test, ACC-max | 4 | 1 | 2 | 1 | no | no |
| test, ACC-min | 54 | 0 | 15 | 0 | no | no |
| test, human | 5 | 6 | 3 | 3 | no | no |
| test, pooled, low point in last 5 s excluded | 62 | 7 | 20 | 4 | no | no |
| test, pooled, W1-flagged pairs excluded | 63 | 7 | 20 | 4 | no | no |
| all pairs, pooled | 171 | 14 | 56 | 11 | yes | yes |
| all pairs, ACC-max | 10 | 3 | 5 | 3 | no | no |
| all pairs, ACC-min | 153 | 2 | 46 | 2 | no | no |
| all pairs, human | 8 | 9 | 5 | 6 | no | no |

Pass 2 population (ACC-min test pairs labelled grows, amended (3)): 54 pairs from 15 events.

platoon4 cut at 861.4 s: latest training search end 745.7; training searches into the 60 s buffer 0, past the cut 0.

## Label at 1.05: v3 to v4, per type

| Type | Changes (v3 -> v4: count) |
| --- | --- |
| ACC-max | dead_band->dead_band: 6, dead_band->grows: 1, dies->dead_band: 1, dies->dies: 3, dies->grows: 1, grows->grows: 8 |
| ACC-min | dead_band->dead_band: 29, dead_band->grows: 2, dies->dead_band: 1, dies->dies: 2, dies->grows: 3, grows->dead_band: 3, grows->grows: 148 |
| human | dead_band->dead_band: 4, dead_band->grows: 2, dies->dead_band: 4, dies->dies: 9, dies->grows: 1, grows->dead_band: 1, grows->grows: 5, no_D->no_D: 2 |

## Every pair whose 1.05 label differs from v3 (20)

| Event | Pos | Type | Split | D v3 | D v4 | v3 | v4 | W1-flagged in v3 | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2019-07-04_platoon4_v2e001 | 3 | ACC-max | train | 1.027 | 1.05 | dead_band | grows | no | follower depth 9.21 -> 9.42 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon4_v2e001 | 5 | ACC-max | train | 0.904 | 0.976 | dies | dead_band | yes | follower depth 7.63 -> 8.23 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon4_v2e003 | 5 | ACC-max | train | 0.516 | 1.086 | dies | grows | yes | follower depth 6.02 -> 12.66 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon5_v2e005 | 4 | ACC-min | train | 1.007 | 1.071 | dead_band | grows | yes | follower depth 15.42 -> 16.40 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon5_v2e005 | 5 | ACC-min | train | 1.077 | 1.013 | grows | dead_band | yes | direct leader depth 15.42 -> 16.40 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon6_v2e002 | 3 | ACC-min | train | 0.919 | 1.03 | dies | dead_band | yes | follower depth 12.78 -> 14.32 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon6_v2e002 | 4 | ACC-min | train | 1.058 | 1.028 | grows | dead_band | yes | follower depth 13.52 -> 14.72 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 12.78 -> 14.32 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon6_v2e002 | 5 | ACC-min | train | 1.1 | 1.011 | grows | dead_band | yes | direct leader depth 13.52 -> 14.72 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon6_v2e004 | 5 | ACC-min | train | 0.455 | 1.314 | dies | grows | yes | follower depth 2.14 -> 6.20 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-05_platoon1_v2e003 | 5 | ACC-min | test | 0.367 | 1.076 | dies | grows | yes | follower depth 3.33 -> 9.77 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-05_platoon2_v2e005 | 5 | ACC-min | train | 0.501 | 1.153 | dies | grows | yes | follower depth 2.71 -> 6.25 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-05_platoon2_v2e010 | 4 | ACC-min | train | 1.041 | 1.088 | dead_band | grows | yes | follower depth 8.78 -> 9.45 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 8.43 -> 8.68 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon3_v2e003 | 2 | human | train | 0.83 | 0.965 | dies | dead_band | yes | follower depth 6.83 -> 7.95 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon3_v2e005 | 2 | human | train | 1.012 | 1.101 | dead_band | grows | yes | follower depth 8.26 -> 8.99 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon3_v2e005 | 3 | human | train | 0.932 | 1.095 | dies | grows | yes | follower depth 7.69 -> 9.84 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 8.26 -> 8.99 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon3_v2e005 | 5 | human | train | 1.074 | 1.007 | grows | dead_band | yes | follower depth 7.32 -> 8.07 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 6.82 -> 8.01 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon10_v2e001 | 2 | human | test | 0.937 | 0.983 | dies | dead_band | yes | follower depth 13.17 -> 13.82 m/s (v3 search stopped at a 0.5 m/s rise before the lower point) |
| 2019-07-04_platoon10_v2e003 | 5 | human | test | 0.923 | 0.986 | dies | dead_band | yes | follower depth 11.38 -> 12.40 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 12.33 -> 12.59 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon10_v2e005 | 3 | human | test | 0.931 | 0.954 | dies | dead_band | yes | follower depth 11.77 -> 12.49 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 12.64 -> 13.09 m/s (v3 search stopped earlier) |
| 2019-07-04_platoon10_v2e005 | 4 | human | test | 1.017 | 1.06 | dead_band | grows | yes | follower depth 11.97 -> 13.24 m/s (v3 search stopped at a 0.5 m/s rise before the lower point); direct leader depth 11.77 -> 12.49 m/s (v3 search stopped earlier) |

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
| ACC | max | test | 2 | 8 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| ACC | max | train | 3 | 12 | 12 | 6 / 2 / 4 | 7 / 4 / 1 | 7 / 5 / 0 | 0 | 6 / 2 / 4 |
| ACC | min | test | 15 | 60 | 60 | 54 / 0 / 6 | 57 / 0 / 3 | 60 / 0 / 0 | 0 | 54 / 0 / 6 |
| ACC | min | train | 28 | 112 | 112 | 90 / 2 / 20 | 98 / 3 / 11 | 103 / 9 / 0 | 2 | 88 / 2 / 20 |
| ACC | min | val | 4 | 16 | 16 | 9 / 0 / 7 | 13 / 0 / 3 | 13 / 3 / 0 | 0 | 9 / 0 / 7 |
| human | none | test | 4 | 16 | 16 | 5 / 6 / 5 | 6 / 8 / 2 | 6 / 10 / 0 | 1 | 4 / 6 / 5 |
| human | none | train | 3 | 12 | 10 | 3 / 3 / 4 | 3 / 5 / 2 | 4 / 6 / 0 | 0 | 3 / 3 / 4 |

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
| Follower not back within 1 m/s by window end | 160 |
| Follower minimum in the last 5 s of the window | 4 |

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

Overall: grows 171, dies 14, dead band 49.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 1 | 3 |
| ACC-max | train | 6 | 2 | 4 |
| ACC-min | test | 54 | 0 | 6 |
| ACC-min | train | 90 | 2 | 20 |
| ACC-min | val | 9 | 0 | 7 |
| human | test | 5 | 6 | 5 |
| human | train | 3 | 3 | 4 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 38 | 3 | 18 |
| 3 | 46 | 4 | 8 |
| 4 | 42 | 5 | 11 |
| 5 | 45 | 2 | 12 |

## Labels at threshold 1.02 (pairs with D)

Overall: grows 188, dies 22, dead band 24.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 4 | 2 | 2 |
| ACC-max | train | 7 | 4 | 1 |
| ACC-min | test | 57 | 0 | 3 |
| ACC-min | train | 98 | 3 | 11 |
| ACC-min | val | 13 | 0 | 3 |
| human | test | 6 | 8 | 2 |
| human | train | 3 | 5 | 2 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 47 | 4 | 8 |
| 3 | 48 | 8 | 2 |
| 4 | 47 | 6 | 5 |
| 5 | 46 | 4 | 9 |

## Labels at threshold 1.0 (pairs with D)

Overall: grows 198, dies 36, dead band 0.

| Type | Split | Grows | Dies | Dead band |
| --- | --- | --- | --- | --- |
| ACC-max | test | 5 | 3 | 0 |
| ACC-max | train | 7 | 5 | 0 |
| ACC-min | test | 60 | 0 | 0 |
| ACC-min | train | 103 | 9 | 0 |
| ACC-min | val | 13 | 3 | 0 |
| human | test | 6 | 10 | 0 |
| human | train | 4 | 6 | 0 |

| Position | Grows | Dies | Dead band |
| --- | --- | --- | --- |
| 2 | 50 | 9 | 0 |
| 3 | 48 | 10 | 0 |
| 4 | 49 | 9 | 0 |
| 5 | 51 | 8 | 0 |

## Small-type rule (test set, primary label 1.05, scored pairs)

| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |
| --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 4 | 1 | 2 | 1 | no | no |
| ACC-min | 54 | 0 | 15 | 0 | no | no |
| human | 5 | 6 | 3 | 3 | no | no |

## Comparison with Makridis et al. (2020)

Reference: 39 events (Table 3) or 102 (Table 2 sum); growing pairs by position 39/22/31/23, 115 of 156 pairs. Our analysed events: 59. Our event rule differs, so this is a sanity check.

| Set | Events | Pairs | Growth measure | Pos 2 | Pos 3 | Pos 4 | Pos 5 | Growing pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all pairs with D | 59 | 234 | D > 1.00 | 50 | 48 | 49 | 51 | 198 of 234 |
| all pairs with D | 59 | 234 | Eq. 6 | 58 | 52 | 50 | 54 | 214 of 234 |
| all pairs with D acc only | 52 | 208 | D > 1.00 | 48 | 46 | 46 | 48 | 188 of 208 |
| all pairs with D acc only | 52 | 208 | Eq. 6 | 52 | 50 | 47 | 51 | 200 of 208 |
| events with all four pairs | 58 | 232 | D > 1.00 | 50 | 48 | 49 | 51 | 198 of 232 |
| events with all four pairs | 58 | 232 | Eq. 6 | 58 | 52 | 50 | 54 | 214 of 232 |
| events with all four pairs acc only | 52 | 208 | D > 1.00 | 48 | 46 | 46 | 48 | 188 of 208 |
| events with all four pairs acc only | 52 | 208 | Eq. 6 | 52 | 50 | 47 | 51 | 200 of 208 |
