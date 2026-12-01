# Amended analysis: events v2 over all campaigns

**Amended analysis** under Docs/prereg_amendment_1.md (commit f9df785). The registered analysis is `Results/events/`.

## Data quality per pair (A2)

| Campaign | Files | Files excluded (r < 0) | Pairs | Passing | Verdict |
| --- | --- | --- | --- | --- | --- |
| astazero | 10 | 0 | 40 | 40 | passes |
| casale | 9 | 0 | 9 | 9 | passes |
| cherasco | 11 | 0 | 15 | 0 | excluded: no pair with r >= 0.99 |
| jrc_low_speed | 24 | 0 | 35 | 11 | passes |
| vicolungo | 12 | 4 | 48 | 4 | passes |
| zalazone | 73 | 1 | 520 | 136 | passes |
| one_vehicle_multiple_drivers | 438 | 0 | 0 | 0 | excluded: no gap column; no per-car speed; fewer than 1 follower |

## Events per campaign

| Campaign | Slowdowns | Recovering | Held (v2) | No hold | Truncated | Analysed events | Pairs | With D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | 109 | 58 | 40 | 2 | 9 | 59 | 236 | 236 |
| casale | 59 | 48 | 6 | 0 | 5 | 1 | 1 | 1 |
| jrc_low_speed | 41 | 32 | 0 | 0 | 9 | 0 | 0 | 0 |
| vicolungo | 9 | 5 | 0 | 2 | 2 | 0 | 0 | 0 |
| zalazone | 82 | 53 | 8 | 0 | 21 | 1 | 4 | 0 |

## Labels per campaign, controller type and headway setting

Pairs with D; grows / dies / dead band. Splits pooled (AstaZero per split in its own summary; every event of another campaign is test).

| Campaign | Type | Setting | Units | Pairs with D | 1.05 | 1.02 | 1.00 | Min in last 5 s | 1.05 without them |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| astazero | ACC | max | 5 | 20 | 9 / 3 / 8 | 11 / 5 / 4 | 12 / 8 / 0 | 4 | 7 / 3 / 6 |
| astazero | ACC | min | 47 | 188 | 151 / 2 / 35 | 169 / 4 / 15 | 173 / 15 / 0 | 6 | 147 / 2 / 33 |
| astazero | human | none | 7 | 28 | 5 / 18 / 5 | 7 / 19 / 2 | 9 / 19 / 0 | 19 | 2 / 5 / 2 |
| casale | ACC | min | 1 | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 1 / 0 / 0 |
| zalazone | ACC | max | 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
