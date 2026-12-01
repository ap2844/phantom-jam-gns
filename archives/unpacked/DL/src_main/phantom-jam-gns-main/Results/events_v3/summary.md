# Amended analysis (2): events v3 over all campaigns

**Amended analysis (2)** under Docs/prereg_amendment_2.md (commit 8c0e52e) (A5 follower-driven dip window, A6 direct-leader floor 0.75 m/s), on the events of amendment 1. Registered analysis (v1): `Results/events/`. Amended analysis (amendment 1, v2): `Results/events_v2/`. Floor check: `floor_check.md`. Deviations: `deviations.md`.

## Pairs and labels per campaign: v1, v2 and v3

Labels at 1.05 over pairs with D (grows / dies / dead band); test set in the last columns.

| Campaign | Analysis | Analysed events | Pairs | With D | 1.05, all | 1.05, test | Pass 2 population |
| --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | v1 (registered) | 33 | 132 | 132 | 123 / 2 / 7 | 44 / 0 / 0 | 44 |
| astazero | v2 (amended) | 59 | 236 | 236 | 165 / 23 / 48 | 62 / 10 / 12 | 54 |
| astazero | v3 (amended (2)) | 59 | 236 | 234 | 165 / 25 / 44 | 61 / 11 / 12 | 53 |
| casale | v2 (amended) | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 |
| casale | v3 (amended (2)) | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 |
| jrc_low_speed | v2 (amended) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| jrc_low_speed | v3 (amended (2)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| vicolungo | v2 (amended) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| vicolungo | v3 (amended (2)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| zalazone | v2 (amended) | 1 | 4 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| zalazone | v3 (amended (2)) | 1 | 4 | 3 | 1 / 1 / 1 | 1 / 1 / 1 | 0 |

## Labels per campaign, controller type and headway setting (amended (2))

### All pairs

| campaign | family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC | max | 5 | 20 | 8 / 5 / 7 | 10 / 7 / 3 | 11 / 9 / 0 | 0 | 8 / 5 / 7 |
| astazero | ACC | min | 47 | 188 | 151 / 6 / 31 | 165 / 7 / 16 | 171 / 17 / 0 | 0 | 151 / 6 / 31 |
| astazero | human | none | 7 | 26 | 6 / 14 / 6 | 7 / 16 / 3 | 9 / 17 / 0 | 0 | 6 / 14 / 6 |
| casale | ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |
| zalazone | ACC | max | 1 | 3 | 1 / 1 / 1 | 2 / 1 / 0 | 2 / 1 / 0 | 0 | 1 / 1 / 1 |

### Test set

| campaign | family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC | max | 2 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| astazero | ACC | min | 15 | 60 | 53 / 1 / 6 | 56 / 1 / 3 | 58 / 2 / 0 | 0 | 53 / 1 / 6 |
| astazero | human | none | 4 | 16 | 4 / 9 / 3 | 5 / 9 / 2 | 6 / 10 / 0 | 0 | 4 / 9 / 3 |
| casale | ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |
| zalazone | ACC | max | 1 | 3 | 1 / 1 / 1 | 2 / 1 / 0 | 2 / 1 / 0 | 0 | 1 / 1 / 1 |

## Small-type rule, pooled test set (amended (2))

| Campaign | Set | Growing pairs | Dying pairs | Growing events | Dying events | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | pooled test | 61 | 11 | 20 | 6 | yes | yes |
| astazero | low point in last 5 s excluded | 61 | 11 | 20 | 6 | yes | yes |
| astazero | W1-flagged pairs excluded | 60 | 5 | 19 | 3 | no | no |
| casale | pooled test | 1 | 0 | 1 | 0 | no | no |
| casale | low point in last 5 s excluded | 1 | 0 | 1 | 0 | no | no |
| casale | W1-flagged pairs excluded | 1 | 0 | 1 | 0 | no | no |
| zalazone | pooled test | 1 | 1 | 1 | 1 | no | no |
| zalazone | low point in last 5 s excluded | 1 | 1 | 1 | 1 | no | no |
| zalazone | W1-flagged pairs excluded | 1 | 1 | 1 | 1 | no | no |

## A8 counts per campaign

### astazero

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

### casale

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

### zalazone

## A8: pairs removed by the direct-leader floor (v3 depths)

Pairs that would otherwise have a D (no controller change, no truncation) and whose direct leader dipped less than the floor.

| Floor | Total | By position | By type |
| --- | --- | --- | --- |
| 1.0 m/s (registered) | 4 | pos 4: 1, pos 5: 1, pos 9: 1, pos 10: 1 | ACC-max: 4 |
| 0.75 m/s (A6, applied) | 1 | pos 9: 1 | ACC-max: 1 |

## A8: truncation, search end and the low-point check, per type

Truncated: still falling at the end of the search (A5 reading 5). Low point in the last 5 s: search ended without a 0.5 m/s rise and the lowest speed falls in its last 5 s (A5 reading 6); v2 column: the same flag on the v2 window. Early stop: search stopped by a rise before the follower fell 0.5 m/s below its start level (descriptive only).

| Type | Pairs | Follower truncated | of which at missing data | Direct leader truncated | Search ended by rise / cap / data | Early stop | Low point in last 5 s, v3 | v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-max | 4 | 0 | 0 | 0 | 4 / 0 / 0 | 0 | 0 | 2 |

## Label at 1.05: v2 to v3, per pair

| Type | Changes (v2 -> v3: count) |
| --- | --- |
| ACC-max | no_D->dead_band: 1, no_D->dies: 1, no_D->grows: 1, no_D->no_D: 1 |

## Deviation W1 (report only): searches stopped at an earlier rise

Flagged: the follower or its direct leader goes more than 0.5 m/s below its v3 dip before the cap. Labels at 1.05 (grows / dies / dead band) with and without flagged pairs; last column: pairs whose label under A5 read literally (stop test from t_fall) differs from v3.

| Set | Type | Pairs with D | Flagged | 1.05 | 1.05 without flagged | Literal reading differs |
| --- | --- | --- | --- | --- | --- | --- |
| all | ACC-max | 3 | 0 | 1 / 1 / 1 | 1 / 1 / 1 | 0 |
| test | ACC-max | 3 | 0 | 1 / 1 / 1 | 1 / 1 / 1 | 0 |

Pooled test set without flagged pairs: 1 growing pairs (1 events), 1 dying (1 events); meets the small-type rule: no.

Held events whose cap anchor t_arr' differs from A1's t_arr: 0 of 0.

