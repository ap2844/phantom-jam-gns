# Data audit: openACC "One vehicle, multiple drivers" campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/one_vehicle_multiple_drivers/audit.json`). **No events, dips, depth ratios D or labels have been computed on these data**, and none can be: the campaign has no leader and no gap. The structure follows `Docs/data_audit.md` (AstaZero), shortened where a section does not apply.

Raw location: `Data/raw/one_vehicle_multiple_drivers/` (441 files, 345,087,683 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `One_vehicle_multiple_drivers_on_road_campaign/`.

## 1. Support files

**One_vehicle_multiple_drivers_on_road_campaign.txt**
- Twelve months (second half of 2016, first half of 2017) on public roads in Europe. **One vehicle and 20 drivers.** Every two weeks a volunteer driver took the car and used it freely, as a personal vehicle; fuel was not provided, so that the driving style was not influenced.
- "The whole experiment was manually driven, there was no ACC."
- Equipment: CAN and OBD. "Big outliers were filtered out and the data were interpolated to achieve a frequency of 10 Hz."
- Columns: Time (s), Speed (m/s), Engine Speed (rpm), Gear (computed with the CO2mpas model).
- Files are trips, named by driver ID and part number. A JRC report is cited for details (JRC107796).

**Veh_specifications.csv**: Fiat 500X (diesel, 103 kW, 2016).

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Files and structure

- 438 data files (`D1_part1.csv` to `D20_part…`), from 20 drivers; driver D3 has the most trips (88 files), D7 the fewest (2).
- Every file has the same four columns: `Time, Speed, Engine Speed, Gear`. **There are no metadata rows, no vehicle order, no second car, no IVS column and no Driver column.**
- 12,103,587 rows, 336.2 hours of driving.

## 3. Time base and values

- Every file starts at 0 s and steps 0.1 s with no breaks.
- Speed 0 to 48.9 m/s; engine speed 0 to 4,947 rpm; gear 0 to 9.

## 4. Gap versus speed-difference consistency

Not applicable: there is no gap and no leader speed.

## 5. Sampling, interpolation and smoothing

Interpolated to 10 Hz after removing large outliers (notes). The smoothing check used for the other campaigns needs per-car speed columns named `Speed<i>` and was not run; it would not change the verdict.

## 6. Pair table

None can be built. `Configs/campaigns.toml` records `loader = "none"`.

## 7. Hours per controller type

336.2 hours of a single car, all human driving. No follower-hours.

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | no | **fail** |
| Speed for every car | one car only; no pair | **fail** |
| At least three followers | none | **fail** |
| Gap-rate vs speed-difference r ≥ 0.99 | not computable | **fail** |

**Verdict: excluded.** A single free-driving car gives no car-following pair. It would suit a study of individual driving style, which is not this project's question.
