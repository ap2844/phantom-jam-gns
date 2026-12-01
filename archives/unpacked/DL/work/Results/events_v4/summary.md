# Amended analysis (3): events v4 over all campaigns and datasets

**Amended analysis (3)** under Docs/prereg_amendment_3.md (commit 79e9d06): A9 dip rule R2 with the next-slowdown boundary; openACC campaigns with the A6 floor 0.75 m/s; new datasets (A10) with their own floors and a time-block split per run. Registered (v1) `Results/events/`, amended (v2) `Results/events_v2/`, amended (2) (v3) `Results/events_v3/`. Rule check: `c9_dip_rule.md`. Floors of the new datasets: `floor_check.md`. Deviations: `deviations.md`.

Datasets excluded by A10: `cats_platoon` (floor 3.0 m/s: 4 of 9 v2 leader slowdowns clear it (c8); none of them in a sheet with a direct pair).

## Pairs and labels per campaign: v1 to v4

Labels at 1.05 over pairs with D (grows / dies / dead band).

| Campaign | Analysis | Analysed events | Pairs | With D | 1.05, all | 1.05, test |
| --- | --- | --- | --- | --- | --- | --- |
| astazero | v1 (registered) | 33 | 132 | 132 | 123 / 2 / 7 | 44 / 0 / 0 |
| astazero | v2 (amended) | 59 | 236 | 236 | 165 / 23 / 48 | 62 / 10 / 12 |
| astazero | v3 (amended (2)) | 59 | 236 | 234 | 165 / 25 / 44 | 61 / 11 / 12 |
| astazero | v4 (amended (3)) | 59 | 236 | 234 | 171 / 14 / 49 | 63 / 7 / 14 |
| casale | v2 (amended) | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 |
| casale | v3 (amended (2)) | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 |
| casale | v4 (amended (3)) | 1 | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 |
| jrc_low_speed | v2 (amended) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| jrc_low_speed | v3 (amended (2)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| jrc_low_speed | v4 (amended (3)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| vicolungo | v2 (amended) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| vicolungo | v3 (amended (2)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| vicolungo | v4 (amended (3)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| zalazone | v2 (amended) | 1 | 4 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| zalazone | v3 (amended (2)) | 1 | 4 | 3 | 1 / 1 / 1 | 1 / 1 / 1 |
| zalazone | v4 (amended (3)) | 1 | 4 | 4 | 1 / 2 / 1 | 1 / 2 / 1 |
| uga_ev | v4 (amended (3)) | 21 | 39 | 39 | 24 / 4 / 11 | 6 / 1 / 6 |
| cats_acc | v4 (amended (3)) | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| carma1 | v4 (amended (3)) | 3 | 5 | 5 | 3 / 0 / 2 | 0 / 0 / 0 |

## Labels per campaign, controller type and headway setting, all pairs (amended (3))

| campaign | family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC | max | 5 | 20 | 10 / 3 / 7 | 11 / 6 / 3 | 12 / 8 / 0 | 0 | 10 / 3 / 7 |
| astazero | ACC | min | 47 | 188 | 153 / 2 / 33 | 168 / 3 / 17 | 176 / 12 / 0 | 2 | 151 / 2 / 33 |
| astazero | human | none | 7 | 26 | 8 / 9 / 9 | 9 / 13 / 4 | 10 / 16 / 0 | 1 | 7 / 9 / 9 |
| casale | ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |
| zalazone | ACC | max | 1 | 4 | 1 / 2 / 1 | 2 / 2 / 0 | 2 / 2 / 0 | 0 | 1 / 2 / 1 |
| uga_ev | ACC | max | 9 | 17 | 10 / 2 / 5 | 13 / 3 / 1 | 14 / 3 / 0 | 0 | 10 / 2 / 5 |
| uga_ev | ACC | min | 6 | 12 | 9 / 0 / 3 | 10 / 0 / 2 | 10 / 2 / 0 | 0 | 9 / 0 / 3 |
| uga_ev | human | none | 6 | 10 | 5 / 2 / 3 | 7 / 2 / 1 | 7 / 3 / 0 | 1 | 4 / 2 / 3 |
| carma1 | ACC | min | 2 | 4 | 3 / 0 / 1 | 3 / 0 / 1 | 4 / 0 / 0 | 0 | 3 / 0 / 1 |
| carma1 | CACC | none | 1 | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 1 / 0 | 0 | 0 / 0 / 1 |

## Labels per campaign, controller type and headway setting, test set (amended (3))

| campaign | family | setting | Events | Pairs with D | 1.05 | 1.02 | 1.00 | Low point in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC | max | 2 | 8 | 4 / 1 / 3 | 4 / 2 / 2 | 5 / 3 / 0 | 0 | 4 / 1 / 3 |
| astazero | ACC | min | 15 | 60 | 54 / 0 / 6 | 57 / 0 / 3 | 60 / 0 / 0 | 0 | 54 / 0 / 6 |
| astazero | human | none | 4 | 16 | 5 / 6 / 5 | 6 / 8 / 2 | 6 / 10 / 0 | 1 | 4 / 6 / 5 |
| casale | ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |
| zalazone | ACC | max | 1 | 4 | 1 / 2 / 1 | 2 / 2 / 0 | 2 / 2 / 0 | 0 | 1 / 2 / 1 |
| uga_ev | ACC | max | 2 | 5 | 2 / 1 / 2 | 3 / 2 / 0 | 3 / 2 / 0 | 0 | 2 / 1 / 2 |
| uga_ev | ACC | min | 2 | 4 | 2 / 0 / 2 | 2 / 0 / 2 | 2 / 2 / 0 | 0 | 2 / 0 / 2 |
| uga_ev | human | none | 2 | 4 | 2 / 0 / 2 | 3 / 0 / 1 | 3 / 1 / 0 | 0 | 2 / 0 / 2 |

## Small-type rule per set (primary label 1.05, scored pairs)

| Campaign | Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | test, pooled | 63 | 7 | 20 | 4 | no | no |
| astazero | test, ACC-max | 4 | 1 | 2 | 1 | no | no |
| astazero | test, ACC-min | 54 | 0 | 15 | 0 | no | no |
| astazero | test, human | 5 | 6 | 3 | 3 | no | no |
| astazero | test, pooled, low point in last 5 s excluded | 62 | 7 | 20 | 4 | no | no |
| astazero | test, pooled, W1-flagged pairs excluded | 63 | 7 | 20 | 4 | no | no |
| astazero | all pairs, pooled | 171 | 14 | 56 | 11 | yes | yes |
| astazero | all pairs, ACC-max | 10 | 3 | 5 | 3 | no | no |
| astazero | all pairs, ACC-min | 153 | 2 | 46 | 2 | no | no |
| astazero | all pairs, human | 8 | 9 | 5 | 6 | no | no |
| casale | test, pooled | 1 | 0 | 1 | 0 | no | no |
| casale | test, ACC-min | 1 | 0 | 1 | 0 | no | no |
| casale | test, pooled, low point in last 5 s excluded | 1 | 0 | 1 | 0 | no | no |
| casale | test, pooled, W1-flagged pairs excluded | 1 | 0 | 1 | 0 | no | no |
| casale | all pairs, pooled | 1 | 0 | 1 | 0 | no | no |
| casale | all pairs, ACC-min | 1 | 0 | 1 | 0 | no | no |
| zalazone | test, pooled | 1 | 2 | 1 | 1 | no | no |
| zalazone | test, ACC-max | 1 | 2 | 1 | 1 | no | no |
| zalazone | test, pooled, low point in last 5 s excluded | 1 | 2 | 1 | 1 | no | no |
| zalazone | test, pooled, W1-flagged pairs excluded | 1 | 2 | 1 | 1 | no | no |
| zalazone | all pairs, pooled | 1 | 2 | 1 | 1 | no | no |
| zalazone | all pairs, ACC-max | 1 | 2 | 1 | 1 | no | no |
| uga_ev | test, pooled | 6 | 1 | 6 | 1 | no | no |
| uga_ev | test, ACC-max | 2 | 1 | 2 | 1 | no | no |
| uga_ev | test, ACC-min | 2 | 0 | 2 | 0 | no | no |
| uga_ev | test, human | 2 | 0 | 2 | 0 | no | no |
| uga_ev | test, pooled, W1-flagged pairs excluded | 6 | 1 | 6 | 1 | no | no |
| uga_ev | all pairs, pooled | 24 | 4 | 18 | 4 | no | no |
| uga_ev | all pairs, ACC-max | 10 | 2 | 8 | 2 | no | no |
| uga_ev | all pairs, ACC-min | 9 | 0 | 6 | 0 | no | no |
| uga_ev | all pairs, human | 5 | 2 | 4 | 2 | no | no |
| carma1 | test, pooled | 0 | 0 | 0 | 0 | no | no |
| carma1 | test, pooled, W1-flagged pairs excluded | 0 | 0 | 0 | 0 | no | no |
| carma1 | all pairs, pooled | 3 | 0 | 2 | 0 | no | no |
| carma1 | all pairs, ACC-min | 3 | 0 | 2 | 0 | no | no |

## W1 check redone and search ends, per campaign and type

| Campaign | Type | Pairs with D | W1 flagged | Search end | 1.05 | 1.05 without W1-flagged |
| --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC-max | 20 | 0 | cap 20 | 10 / 3 / 7 | 10 / 3 / 7 |
| astazero | ACC-min | 188 | 0 | cap 124, next_slowdown 64 | 153 / 2 / 33 | 153 / 2 / 33 |
| astazero | human | 26 | 0 | cap 27, data 1 | 8 / 9 / 9 | 8 / 9 / 9 |
| casale | ACC-min | 1 | 0 | cap 1 | 1 / 0 / 0 | 1 / 0 / 0 |
| zalazone | ACC-max | 4 | 0 | cap 4 | 1 / 2 / 1 | 1 / 2 / 1 |
| uga_ev | ACC-max | 17 | 0 | cap 11, next_slowdown 6 | 10 / 2 / 5 | 10 / 2 / 5 |
| uga_ev | ACC-min | 12 | 0 | next_slowdown 11, cap 1 | 9 / 0 / 3 | 9 / 0 / 3 |
| uga_ev | human | 10 | 0 | next_slowdown 5, cap 5 | 5 / 2 / 3 | 5 / 2 / 3 |
| carma1 | ACC-min | 4 | 0 | cap 4 | 3 / 0 / 1 | 3 / 0 / 1 |
| carma1 | CACC | 1 | 0 | cap 1 | 0 / 0 / 1 | 0 / 0 / 1 |

## Label changes v3 -> v4 at 1.05 (openACC campaigns)

| Campaign | Type | Changes |
| --- | --- | --- |
| astazero | ACC-max | dead_band->dead_band: 6, dead_band->grows: 1, dies->dead_band: 1, dies->dies: 3, dies->grows: 1, grows->grows: 8 |
| astazero | ACC-min | dead_band->dead_band: 29, dead_band->grows: 2, dies->dead_band: 1, dies->dies: 2, dies->grows: 3, grows->dead_band: 3, grows->grows: 148 |
| astazero | human | dead_band->dead_band: 4, dead_band->grows: 2, dies->dead_band: 4, dies->dies: 9, dies->grows: 1, grows->dead_band: 1, grows->grows: 5, no_D->no_D: 2 |
| casale | ACC-min | grows->grows: 1 |
| zalazone | ACC-max | dead_band->dead_band: 1, dies->dies: 1, grows->grows: 1, no_D->dies: 1 |

Every changed pair, with its reason: `<campaign>/summary.md`.

## Comparison with Makridis et al. (2020), AstaZero, v1 to v4

Reference: 39 events (Table 3) or 102 (Table 2 sum); growing pairs by position 39 / 22 / 31 / 23, 115 of 156. Our event rules differ, so this is a sanity check.

| Analysis | Set | Events | Pairs | D > 1.00 by position 2 / 3 / 4 / 5 | D > 1.00 | Eq. 6 by position | Eq. 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 (registered) | all pairs with D | 33 | 132 | 33 / 31 / 33 / 32 | 129 of 132 | 33 / 32 / 31 / 30 | 126 of 132 |
| v1 (registered) | ACC only | 33 | 132 | 33 / 31 / 33 / 32 | 129 of 132 | 33 / 32 / 31 / 30 | 126 of 132 |
| v2 (amended) | all pairs with D | 59 | 236 | 48 / 48 / 48 / 50 | 194 of 236 | 57 / 50 / 50 / 52 | 209 of 236 |
| v2 (amended) | ACC only | 52 | 208 | 46 / 46 / 45 / 48 | 185 of 208 | 52 / 48 / 46 / 51 | 197 of 208 |
| v3 (amended (2)) | all pairs with D | 59 | 234 | 50 / 46 / 48 / 47 | 191 of 234 | 56 / 50 / 49 / 50 | 205 of 234 |
| v3 (amended (2)) | ACC only | 52 | 208 | 48 / 45 / 45 / 44 | 182 of 208 | 52 / 48 / 46 / 46 | 192 of 208 |
| v4 (amended (3)) | all pairs with D | 59 | 234 | 50 / 48 / 49 / 51 | 198 of 234 | 58 / 52 / 50 / 54 | 214 of 234 |
| v4 (amended (3)) | ACC only | 52 | 208 | 48 / 46 / 46 / 48 | 188 of 208 | 52 / 50 / 47 / 51 | 200 of 208 |

