# Data audit: CARMA1 CACC/ACC platoon test data (FHWA TFHRC, Aberdeen, July 2016)

Audit of the raw files only, 24 Nov 2026, before amendment 3. No event, dip, D or label was computed. Leader-only slowdown counts are given as allowed. Items marked **unconfirmed** could not be checked against a primary source.

## 1. Source and licence

- catalog.data.gov "Test Data of Proof-of-Concept Vehicle Platooning Based on Cooperative Adaptive Cruise Control (CACC)", data.transportation.gov dataset `wpek-zziu` (DOI 10.21949/1504510), published by FHWA through the ITS JPO DataHub. Tabular (Socrata): 524 792 rows, 488 columns.
- Licence as it appears (dataset metadata, `Data/raw/carma1/metadata.json`): "Creative Commons Attribution | Share Alike 3.0 Unported" (`licenseId: CC_30_BY_SA`, terms link creativecommons.org/licenses/by-sa/3.0/legalcode). "Rights: public". Recommended citation: "U.S. Department of Transportation Intelligent Transportation Systems Joint Program Office. (2016). Test Data of Proof-of-Concept Vehicle Platooning Based on Cooperative Adaptive Cruise Control (CACC). [Dataset]. Provided by ITS DataHub through Data.transportation.gov. Accessed 2026-11-24 from http://doi.org/10.21949/1504510".
- Documentation: the two attachments (`docs/CACC_Platooning_Data_Elements.xlsx`, `docs/Data_Elements_Description.docx`), and the Volpe report DOT-VNTSC-FHWA-17-13, "Test and Evaluation of Vehicle Platooning Proof-of-Concept Based on Cooperative Adaptive Cruise Control" (April 2017, rosap.ntl.bts.gov/view/dot/1038). The report was read for its run list (Table 12), modes and speed sources.

## 2. Files

`python -m phantomjam.download_external --dataset carma1` downloads a **column subset**: 143 of 488 columns. These are the run, time and elapsed time, plus 28 fields per vehicle: speeds, PinPoint position and velocity with their accuracies, radar range and range rate, CACC gap and mode fields, ACC gap setting and status, pedals, and IDs. The rest are DSRC radio diagnostics and CAN time stamps. The download is one CSV per run (`runs/run01.csv` … `run72.csv`), plus `metadata.json` and the two attachments: 75 files, 372 MB. Runs 31 to 39 have one row each.

Vehicle suffixes: `-bl` BLACK, `-grn` GREEN, `-gry` GREY, `-ag` SILVER, `-wt` WHITE. Five 2013 Cadillac SRX (report section 4).

## 3. Sampling rate, time

**20 Hz** in the table (0.05 s steps in `elapsed_time (s)`, with a few duplicated stamps). Rows are returned out of time order, so they are sorted, de-duplicated, and every second sample is taken (0.1 s grid). Gaps of at most 0.3 s in a series are linearly interpolated (radar range is missing in 6 to 32% of rows, almost always single samples). Longer gaps stay missing.

**Run titles.** Every Table 12 title matches the minute of a dataset run's first `bin_utc_time` **in UTC**: 16 of 16. Runs 28, 29 and 30 are 26 Jul 15:36, 15:46 and 15:58. Runs 49 to 53 are 27 Jul 15:07, 15:16, 16:27, 16:34 and 16:41, and run 59 is 27 Jul 18:34. Runs 61, 63 and 68 to 72 are 28 Jul 12:26, 13:30, 14:45, 14:56, 15:04, 15:15 and 15:22. The other 56 runs are not platoon runs in Table 12 (leader-only speed tests, scenario 2.2, or not listed), and are not used.

## 4. Vehicle order, controller type and headway (Table 12)

| Runs | Scenario | Mode | Followers | Type used |
| --- | --- | --- | --- | --- |
| 26 Jul 15:36, 15:46, 15:58 | 1.4 | ACC | 4, production ACC at the minimum time gap (1.1 s) behind the leader's production CC at 55 mph (or 55-60-45 mph) | ACC-min |
| 27 Jul 15:07, 15:16, 16:27, 16:34, 16:41 | 2.4 | Hybrid | 4, production ACC at the minimum gap; leader on the CACC speed profile 60-45-60 mph, limits 0.25 m/s² | ACC-min |
| 27 Jul 18:34; 28 Jul 12:26, 13:30 | 3.3 | CACC | 1 (WHITE) | CACC |
| 28 Jul 14:45, 14:56, 15:04, 15:15, 15:22 | 3.4 | CACC | 4, CACC at a set time gap of 1.2 s; leader 60-45-60 mph, limits 1.0 / 0.3 m/s² | **CACC (its own type, never pooled with ACC)** |

- The leader is BLACK in every run. The follower order of each run is Table 12's "FV Sequence" (in `Configs/datasets.toml`).
- **Order check:** PinPoint `local_north/east` are relative to "the arbitrary local frame origin" (data elements sheet), and they are missing for whole cars in many runs. Where both cars of a pair have them, PinPoint distance minus radar range is 1.0 to 5.0 m for 8 pairs, about one car length, which fits the Table 12 order. It is 9.8 to 16.2 m (and −11.9 m) for 4 pairs, and 263 to 1019 m for 7 pairs (separate frames). **The order is taken from the report and could not be confirmed in the data beyond those 8 pairs.**
- **Mode fields.** `command_mode_CACC` (2), `override_enabled_CACC` (1) and `desTGapPVeh_CACC` (1.2) read the same in ACC, Hybrid and CACC runs, so the type comes from Table 12, not from the fields. `ACCHdwyStg_PreCACC_SRX` is 1 for the followers and 3 for the leader. **Unconfirmed** that 1 means "near", the minimum setting.

## 5. Gap and speed

- **Gap: the follower's production front radar, `FLRRTrk1Range_SRX`** (range to the preceding vehicle; the report computes time gap from it). A range of 0 means no target. It is set missing before the short-gap fill: 0 to 1345 samples per pair (`Results/stats/carma1/conversion.json`). A GPS gap was not formed (section 4).
- **Speed: `speed_CACC`** (GPS-based CACC speed), the report's choice (section 4.3.2). For WHITE in ACC and Hybrid runs, `velocity_fwd_PINPOINT` is used, because the report's footnote 7 says WHITE's `speed_CACC` "exhibited a lag of ~16 s" there. `speed_CACC` repeats its previous value in about 36% of 0.1 s samples (it updates more slowly than the table). PinPoint speed is missing for whole cars in many runs, so it cannot replace `speed_CACC` throughout.

## 6. Authors' exclusions

The report says "a number of runs were excluded from the analysis because one or more CACC vehicles exhibited clear system failures (e.g., Basic Safety Message (BSM) dropouts …)". The fully assessed runs are marked in bold in Table 12. The bold was lost in text extraction, so **which runs the authors excluded is unconfirmed**. No authors' exclusion is applied. The data-quality rules below exclude most CACC pairs anyway.

## 7. Measured speed noise

| Steady pieces | σ_diff | σ_resid | **Noise used** |
| --- | --- | --- | --- |
| 724 | 0.012 m/s | 0.023 m/s | **0.023 m/s** |

σ_diff is low partly because `speed_CACC` holds values (repeated samples have zero second difference). σ_resid is the larger and is used.

## 8. Quality rules (AstaZero rules; A2 per pair)

| Rule | Result |
| --- | --- |
| Gap column | yes (radar) |
| Per-car speed | yes |
| At least one follower | 4 direct pairs (1 in the 3.3 runs) |
| Per-pair r ≥ 0.99 | 10 of 55 pairs pass in files kept; 4 files excluded whole for a pair at r < 0 (16 pairs) |
| Pooled r (registered rule, information only) | 0.321 |

| Run | Mode | r per pair | A2 | Leader slowdowns, v2 (rec. / held / no hold / trunc.) | Pair-table rows kept |
| --- | --- | --- | --- | --- | --- |
| 26 Jul 15:36 | ACC | p2 0.9919, p3 0.9150, p4 0.9879, p5 −0.6518 | file excluded (r < 0) | 0 / 1 / 0 / 1 | 12608 of 13675 |
| 26 Jul 15:46 | ACC | p2 0.9791, p3 0.9200, p4 0.7060, p5 −0.4941 | file excluded (r < 0) | 2 / 1 / 0 / 1 | 5676 of 14331 |
| 26 Jul 15:58 | ACC | p2 0.9755, p3 0.9808, p4 0.9813, p5 0.9805 | no pair passes | 0 / 2 / 0 / 1 | 25514 of 26363 |
| 27 Jul 15:07 | Hybrid | p2 0.9938, p3 0.7177, p4 0.0814, p5 0.9927 | pass 2, 5 | 0 / 1 / 0 / 0 | 7523 of 11789 |
| 27 Jul 15:16 | Hybrid | p2 0.4381, p3 −0.1723, p4 0.9874, p5 0.9915 | file excluded (r < 0) | 0 / 1 / 0 / 1 | 7856 of 14370 |
| 27 Jul 16:27 | Hybrid | p2 0.9918, p3 0.9909, p4 0.9866, p5 0.3707 | pass 2, 3 | 1 / 1 / 0 / 1 | 10597 of 14355 |
| 27 Jul 16:34 | Hybrid | p2 0.9873, p3 0.9764, p4 0.6286, p5 −0.0429 | file excluded (r < 0) | 0 / 1 / 0 / 1 | 7794 of 14367 |
| 27 Jul 16:41 | Hybrid | p2 0.6692, p3 0.5864, p4 0.1932, p5 0.9532 | no pair passes | 1 / 1 / 0 / 1 | 6683 of 13676 |
| 27 Jul 18:34 | CACC | p2 0.0771 | no pair passes | 1 / 2 / 0 / 1 | 0 of 4810 |
| 28 Jul 12:26 | CACC | p2 n/a (no overlap) | no pair passes | 0 / 1 / 0 / 1 | 0 of 0 |
| 28 Jul 13:30 | CACC | p2 0.9959 | pass 2 | 0 / 1 / 1 / 1 | 3207 of 4841 |
| 28 Jul 14:45 | CACC | p2 0.9916, p3 0.9931, p4 0.9769, p5 0.9751 | pass 2, 3 | 0 / 1 / 1 / 1 | 10949 of 13224 |
| 28 Jul 14:56 | CACC | p2 0.9733, p3 0.9930, p4 0.9875, p5 0.9953 | pass 3, 5 | 0 / 1 / 0 / 1 | 13622 of 14135 |
| 28 Jul 15:04 | CACC | p2 0.9737, p3 0.9535, p4 0.3075, p5 0.2206 | no pair passes | 0 / 1 / 1 / 1 | 14604 of 15737 |
| 28 Jul 15:15 | CACC | p2 0.9853, p3 0.9860, p4 0.2105, p5 0.9891 | no pair passes | 0 / 1 / 1 / 1 | 13892 of 15300 |
| 28 Jul 15:22 | CACC | p2 0.8945, p3 0.9923, p4 0.9891, p5 0.9846 | pass 3 | 0 / 1 / 1 / 1 | 13584 of 15409 |

Passing pairs: ACC-min 4 (27 Jul 15:07 p2, p5; 16:27 p2, p3) and CACC 6 (13:30 p2; 14:45 p2, p3; 14:56 p3, p5; 15:22 p3). Treating radar range 0 as missing raised several r values, for example 14:45 p2 from 0.24 to 0.99. The low r of many pairs comes from radar track jumps; this is recorded, not repaired.

Leader-only: 23 slowdowns pass event rule v2 (5 recovering, 18 held, the 60 → 45 mph steps held for minutes), 5 do not hold, and 15 are truncated. Leader depths run from 2.8 to 13.5 m/s (most 6.7 m/s).

Pair-table consistency tolerance (A10): the median RMSE of the passing pairs is 0.134 m/s, so the tolerance is 1.32 m/s. At 0.2 m/s, 1% of computable rows were kept (held speed values against an asynchronous radar); at 1.32 m/s, 75% are kept.

## 9. Floor (c8)

At 0.023 m/s and 0.1 s: 0.5 m/s gives 0.939 to 1.064 (outside) and 0.75 m/s gives 0.957 to 1.046 (inside). **Floor 0.75 m/s**, the same as AstaZero's A6 floor. All 23 v2 leader slowdowns clear it. **Kept.**
