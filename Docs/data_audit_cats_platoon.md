# Data audit: CATS Lab AV platooning field experiment data (Shi and Li 2021)

Audit of the raw files only, 24 Nov 2026, before amendment 3. No event, dip, D or label was computed. Leader-only slowdown counts are given as allowed. Items marked **unconfirmed** could not be checked against a primary source.

## 1. Source and licence

- Repository: github.com/CATS-Lab/Filed-Experiment-Data-AV_Platooning_Data (default branch `main`, last push 6 Jan 2023). Every file was downloaded.
- The README cites Shi, X. and Li, X., 2021, "Empirical Study on Car Following Characteristics of Automated Vehicles with Different Headway Settings", TR-C, DOI 10.1016/j.trc.2021.103134; and Shi and Li 2021, TR-B (preprint DOI 10.13140/RG.2.2.25353.67681).
- Licence text as it appears (README): "This work is published under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode) licesne.", followed by a CC BY-SA badge. **This is the same contradiction as the ACC repository:** the link and badge say CC BY-SA 4.0, but the link points to CC BY-NC 4.0, and there is no licence file. **Unconfirmed**; read conservatively as both.

## 2. Files

5 files, 0.45 MB: `README.md`, `Experiment plan 2.xlsx`, and `Platoon raw data/Leading.xlsx`, `Black-Mid.xlsx`, `Red-Last.xlsx`. Sheets per car file:
- `Leading`: `1, 2-4, 5, 6-10, 11-15, 16-17, 18-20, 201, 202, 203`.
- `Black-Mid`: `1, 2-4, 5, 6-10, 11-15, 16-17, 18-20, 21`.
- `Red-Last`: `1, 2-4, 5, 6-10, 11-15, 16-17, 18-20, 21, 201, 202, 203`.

Columns: `Index, GPS time, Lat, Lon, SoG` (time format as in `Docs/data_audit_cats_acc.md`). The date is 2 Jul 2020 by the GPS-week reading.

## 3. Sampling rate actually in the files

**1 Hz** (1.000 s steps in every sheet). The files are linearly interpolated to 0.1 s between consecutive 1 s samples. SoG is m/s (ratio to the position rate 1.002).

## 4. Vehicle order, controller type, headway

- Car order from the file names, Leading → Black-Mid → Red-Last. **Checked from positions:** in every sheet with both cars, 0.0% of the projections are negative (follower speed above 5 m/s).
- `Experiment plan 2.xlsx`: "Headway (1 Shortest, 4 Longest) Three Vehicle Platoon Test". Tests 1 to 20 are "High speed, Headway 1 test" (55 to 50 mph, period 18 to 26 s). Tests 21 to 80 (headways 2 to 4) appear in the plan but not in the data. Tests 101 to 172 (mixed ACC/HV orders) are not in the data either. Rows 201 to 203 list the colours white, red, black with HV/AV settings (201: HV HV AV; 202: HV AV HV; 203: HV HV HV).
- **The data contradict the plan's headway numbering.** The median gap grows by sheet group: tests 1 to 5 about 26 and 24 m (pairs 2 and 3), 6 to 10 about 33 and 31 m, 11 to 15 about 42 and 40 m, 16 to 20 about 53 and 51 m. That is the ladder of test0501's headways 1 to 4 (24, 32, 41, 53 m). The 20 tests are therefore most likely 4 headways × 5 tests, not 20 tests at headway 1. The conversion labels them ACC-min per the plan. **Unconfirmed**; it does not matter, because the dataset is excluded (section 9).
- Types: every car is an AV under ACC (plan title). **Unconfirmed:** whether every car was under ACC in every test, and the vehicle models.
- Sheet `21` has no Leading (platoon-leader) data and is not converted. Sheets `201` to `203` have Leading and Red-Last but no Black-Mid, so no direct pair exists in them.

## 5. Gap

From GPS positions, as for the other CATS data: signed antenna distance minus a nominal 4.8 m (**unconfirmed** lengths).

## 6. Authors' exclusions

None stated.

## 7. Measured speed noise (1 Hz samples)

| Steady pieces | σ_diff | σ_resid | **Noise used** |
| --- | --- | --- | --- |
| 25 | 0.027 m/s | 0.044 m/s | **0.044 m/s** |

## 8. Quality rules (A2 per pair)

| Rule | Result |
| --- | --- |
| Gap column or computable gap | computable from GPS positions |
| Per-car speed | yes |
| At least one follower | 2 direct pairs in sheets 1 to 20; none in 201 to 203 |
| Per-pair r ≥ 0.99 | 14 of 14 pairs pass (0.9933 to 0.9984) |

Leader-only: **sheets 1 to 20 contain no platoon-leader slowdown that passes event rule v2.** Their 55 → 50 mph steps (2.2 m/s) never fall 2 m/s within 10 s of the 5 s start mean. The 9 v2 slowdowns of the dataset (depths 2.0 to 16.8 m/s) all lie in sheets 201 to 203, which have no direct pair. 3 more slowdowns are truncated.

## 9. Floor (c8) and verdict

At 0.044 m/s and 1 s: 2.0 m/s gives 0.946 to 1.056 (outside) and 3.0 m/s gives 0.961 to 1.041 (inside). **Floor 3.0 m/s.** Only 4 of the 9 v2 leader slowdowns are at least 3.0 m/s deep, fewer than the 5 fixed in `Checks/c8_dip_floor.py`. **Excluded: almost no leader dip clears the floor.** Independently of the floor, no slowdown that passes event rule v2 falls in a sheet with a direct pair, so the dataset could give no labelled pair at all.
