# Data audit: CATS Lab ACC field experiment data (test0501, test1118, test1124)

Audit of the raw files only, 24 Nov 2026, before amendment 3. No event, dip, D or label was computed. Leader-only slowdown counts are given as allowed. Items marked **unconfirmed** could not be checked against a primary source.

## 1. Source and licence

- Repository: github.com/CATS-Lab/Filed-Experiment-Data-ACC_Data (default branch `main`, last push 6 Jan 2023). Every file was downloaded (`python -m phantomjam.download_external --dataset cats_acc`).
- The README cites Shi and Li 2021, TR-C, DOI 10.1016/j.trc.2021.103134, and three other papers.
- Licence text as it appears (README): "This work is published under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode) licesne." It is followed by a CC BY-SA badge image (`by-sa.png`).
  - **The README contradicts itself:** the link text and badge say CC BY-SA 4.0, while the link target is the CC BY-NC 4.0 legal code. GitHub detects no licence file (`license: null`). **Unconfirmed** which licence the authors intend. We read it conservatively, as both share-alike and non-commercial. Our use (course project, data not redistributed, attribution given) meets both.

## 2. Files

22 files, 10.4 MB (`Data/raw/cats_acc/MANIFEST.json`):
- `README.md`; `Q&A` (two questions on GPS time and "SoG").
- `test0501/`: `Experiment plan new.xlsx`, `Leading vehicle.xlsx`, `Following vehicle.xlsx`. One sheet per group of tests: `1-8, 9-10, 11-18, 19-20, 21-27, 28-29, 30, 31-32, 33-40`.
- `test1118/`: `test description`, `test1.xlsx` … `test5.xlsx`.
- `test1124/`: `test description`, `test1.xlsx` … `test10.xlsx`.
- In the test1118 and test1124 workbooks, sheets `veh 1` to `veh 5` each hold one car. `test1124/test4.xlsx` and `test5.xlsx` have an **empty `veh 2` sheet**.

Columns:
- test1118 and test1124 (no header): index, GPS time, longitude, latitude, speed (m/s). The "test description" says "Column 2: time (s) / Column 3: longitude (deg) / Column 4: latitude (deg) / Column 5: speed (m/s)". Checked: column 3 holds values near −82 and column 4 values near 28.
- test0501: header `Index, GPS time, Lat, Lon, SoG`.

GPS time is a string `WWWW:Dsssss.s`: GPS week, then one digit for the day of the week, then seconds of the day. The Q&A says to delete the leading part. This reading gives 18 Nov 2020 for test1118 and 24 Nov 2020 for test1124, matching the folder names. One car's series rolls over at 86 400 s. For test0501 it gives 26 Apr 2020, while the folder name suggests 1 May: **the test0501 date is unconfirmed.** Times within a sheet are consistent either way.

## 3. Sampling rate actually in the files

The sources disagree (the Q&A says "either 10hz or 1hz"). The files show:
- **test1118 and test1124: 10 Hz.** 0.1 s steps, with occasional breaks of 0.2 to 10 s within a car's series.
- **test0501: 1 Hz.** 1.000 s steps.

The 1 Hz files are linearly interpolated to 0.1 s, only between consecutive samples exactly 1 s apart. Noise and the floor use the original 1 Hz samples.

SoG/speed is m/s. The ratio of the speed column to the position rate is 1.002 in every file checked.

## 4. Vehicle order, controller type, headway

- test1118 and test1124: "Vehicle setting: veh1: HV, veh2: AV, veh3: AV, veh4: HV, veh5: HV." **Order checked from positions:** veh 1 → veh 2 → … → veh 5 (0.0% negative projections in the files checked; 0.6% for veh 1 → veh 3 when veh 2 is missing). Types: followers veh 2 and veh 3 are ACC with an **unknown setting** (`ACC-unknown`; no headway given for these days), and veh 4 and veh 5 are human. Test settings (description): test1118 tests 1 and 2 cruise at 35 mph and tests 3 to 5 oscillate 35–20 mph; test1124 tests 1 to 4 cruise at 55 or 50 mph and tests 5 to 10 oscillate 55–45, 55–50 or 55–40 mph.
- test0501: two cars, `Leading` and `Following` (ACC). `Experiment plan new.xlsx`: "Headway (1 Shortest, 4 Longest)". Tests 1–10 use headway 1, 11–20 headway 2, 21–30 headway 3, 31–40 headway 4, each from 55 mph to targets of 53 to 45 mph. Sheet → headway: `1-8, 9-10` → 1 (ACC-min); `11-18, 19-20` → 2 and `21-27, 28-29, 30` → 3 (both ACC-mid, prereg 2.5); `31-32, 33-40` → 4 (ACC-max). The data agree: the median follower gap at speeds above 5 m/s is 24 m for headway 1 (sheets 1-8 and 9-10), 32 m for headway 2, 41 to 42 m for headway 3, and 53 to 54 m for headway 4, with no negative gap (order confirmed). **Unconfirmed:** the vehicle models and the time gaps of the four settings.
- When veh 2 is missing (test1124 tests 4 and 5), pair 3 (veh 2 → veh 3) does not exist and veh 1 → veh 3 is not a direct pair. Only pairs 4 and 5 remain.

## 5. Gap

There is no gap column. **The gap is computed from GPS positions**, as for UGA: signed antenna distance minus the leader's length. **Unconfirmed:** vehicle lengths, so a nominal 4.8 m is used (a constant offset; it does not affect gap rates or D). At standstill the heading is undefined, and some gaps come out negative; the gap-range rule removes them.

## 6. Authors' exclusions

None stated in the repository. None applied.

## 7. Measured speed noise (method as `Docs/data_audit_uga_ev.md` section 7)

| Sampling | Files | Steady pieces | σ_diff | σ_resid | **Noise used** |
| --- | --- | --- | --- | --- | --- |
| 0.1 s (test1118, test1124) | 15 | 66 | 0.024 m/s | 0.045 m/s | **0.045 m/s** |
| 1 s (test0501) | 9 | 164 | 0.012 m/s | 0.023 m/s | **0.023 m/s** |

## 8. Quality rules (AstaZero rules; A2 per pair)

| Rule | Result |
| --- | --- |
| Gap column or computable gap | computable from GPS positions |
| Per-car speed | yes |
| At least one follower | up to 4 direct pairs (test0501: 1) |
| Per-pair r ≥ 0.99 | 54 of 65 pairs pass; no file has a pair at r < 0; two pairs have no r (no overlap) |
| Pooled r (registered rule, information only) | 0.909 |

| Run | r per pair | A2 | Leader slowdowns, v2 (rec. / held / no hold / trunc.) | Pair-table rows kept |
| --- | --- | --- | --- | --- |
| test0501_1-8 | p2 0.9964 | pass 2 | 4 / 0 / 0 / 1 | 5451 of 5451 |
| test0501_9-10 | p2 0.9965 | pass 2 | 2 / 0 / 0 / 0 | 1531 of 1531 |
| test0501_11-18 | p2 0.9969 | pass 2 | 4 / 0 / 0 / 1 | 5351 of 5351 |
| test0501_19-20 | p2 0.9973 | pass 2 | 2 / 0 / 0 / 0 | 1491 of 1491 |
| test0501_21-27 | p2 0.9970 | pass 2 | 3 / 0 / 0 / 1 | 4471 of 4471 |
| test0501_28-29 | p2 0.9975 | pass 2 | 2 / 0 / 0 / 1 | 1771 of 1771 |
| test0501_30 | p2 0.9971 | pass 2 | 1 / 0 / 0 / 0 | 901 of 901 |
| test0501_31-32 | p2 0.9953 | pass 2 | 0 / 0 / 0 / 0 | 1871 of 1871 |
| test0501_33-40 | p2 0.9980 | pass 2 | 6 / 0 / 0 / 0 | 5191 of 5191 |
| test1118_test1 | p2 0.9969, p3 0.9987, p4 0.9991, p5 0.9700 | pass 2, 3, 4 | 0 / 0 / 0 / 0 | 2764 of 4063 |
| test1118_test2 | p2 0.9982, p3 0.9993, p4 0.9990, p5 0.8775 | pass 2, 3, 4 | 0 / 0 / 0 / 1 | 2251 of 4308 |
| test1118_test3 | p2 0.9993, p3 0.7864, p4 0.9992, p5 0.9920 | pass 2, 4, 5 | 1 / 0 / 0 / 1 | 3054 of 4845 |
| test1118_test4 | p2 0.9993, p3 0.9996, p4 0.9991, p5 0.9979 | pass all | 2 / 0 / 0 / 0 | 2515 of 5181 |
| test1118_test5 | p2 0.8089, p3 0.9714, p4 0.9199, p5 0.9941 | pass 5 | 6 / 1 / 0 / 0 | 8675 of 17677 |
| test1124_test1 | p2 0.9980, p3 n/a, p4 0.9979, p5 0.9988 | pass 2, 4, 5 | 0 / 0 / 0 / 3 | 5987 of 7735 |
| test1124_test2 | p2 0.9926, p3 0.9967, p4 0.9934, p5 0.9950 | pass all | 0 / 0 / 0 / 3 | 1566 of 7510 |
| test1124_test3 | p2 0.9919, p3 n/a, p4 0.9931, p5 0.9989 | pass 2, 4, 5 | 0 / 0 / 0 / 1 | 1732 of 6240 |
| test1124_test4 | p4 0.9986, p5 0.9995 | pass 4, 5 | 0 / 0 / 0 / 1 | 0 of 3558 |
| test1124_test5 | p4 0.9947, p5 0.9912 | pass 4, 5 | 1 / 0 / 0 / 7 | 1950 of 5420 |
| test1124_test6 | p2 0.9996, p3 0.9991, p4 0.9989, p5 0.9995 | pass all | 1 / 0 / 0 / 2 | 6388 of 8381 |
| test1124_test7 | p2 0.9989, p3 0.9930, p4 0.9906, p5 0.4088 | pass 2, 3, 4 | 3 / 0 / 0 / 2 | 4887 of 11546 |
| test1124_test8 | p2 0.9997, p3 0.9989, p4 0.9986, p5 0.9959 | pass all | 5 / 0 / 0 / 1 | 6277 of 12005 |
| test1124_test9 | p2 0.9933, p3 0.9962, p4 0.9831, p5 0.9978 | pass 2, 3, 5 | 1 / 0 / 0 / 3 | 6149 of 11453 |
| test1124_test10 | p2 0.7602, p3 0.9993, p4 0.9984, p5 0.9993 | pass 3, 4, 5 | 3 / 0 / 0 / 3 | 6653 of 12880 |

Leader-only: 48 slowdowns pass event rule v2 (47 recovering, 1 held) and 32 are truncated, mostly the stop at the end of a test. Leader depths run from 2.0 to 16.7 m/s. The low pair-table yield in the 10 Hz files comes from the cars' different logging spans and their breaks: the common, gap-free overlap of two cars is fragmented. That is a data fact, not the consistency rule, which drops 1.3% of samples at the A10 tolerance of 0.65 m/s (median RMSE 0.066 m/s).

## 9. Floor (c8)

At 0.045 m/s and 0.1 s, the smallest dip inside 1 ± 0.05 is 1.5 m/s (0.958 to 1.045). At 0.023 m/s and 1 s it is also 1.5 m/s (0.960 to 1.041); 1.0 m/s gives 0.945 to 1.057, because a 1 Hz start level averages only 5 samples. **Floor 1.5 m/s.** All 48 v2 leader slowdowns clear it. **Kept.**
