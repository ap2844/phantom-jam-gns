# Data audit: openACC Casale campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/casale/audit.json`) and the pair-table builder (`phantomjam.load_campaign`, `Results/stats/casale/drop_report.json`). **No events, dips, depth ratios D or labels have been computed on these data.** The structure follows `Docs/data_audit.md` (AstaZero).

Raw location: `Data/raw/casale/` (12 files, 11,782,281 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `Casale/`.

## 1. Support files

**Casale_notes.txt**
- One day, 27.10.2020, on public roads in northern Italy (Ispra to Casale Monferrato and back). **Two vehicles**; the order never changes.
- The follower drove with ACC on throughout, except where the driver braked manually; the notes say these instances "are known and reported in the csv files".
- Equipment: Ublox 9 GNSS and OBD. "Parts with tolls, tunnels were removed from the dataseries. Cubic splines interpolation was implemented to achieve 10 Hz frequency. Data are not filtered."
- The leader was recorded with a different protocol, so it has no altitude or U column.
- Column definitions are the same as AstaZero's (Speed is "Raw Speed (Doppler)"; IVS is "computed from GNSS data after bumper to bumper correction").

**Veh_specifications.csv**: Hyundai Nexo (fuel cell, 2019) and SsangYong Rexton (diesel, 2019). No vehicle lengths.

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Per-file metadata and structure

| File | Date | Vehicle order (pos 1 → n) | N | ACC | Setting | Min | Direct pairs | Driver values (samples) | Missing cells | IVS < 0 | IVS > 120 | r min / median | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| part3.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 4.2 | 2 | D2: ACC 2530 | 0 | 0 | 0 | 0.999 / 0.999 | 0.0 |
| part4.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 1.9 | 2 | D2: ACC 1151 | 0 | 0 | 0 | 0.999 / 0.999 | 67.0 |
| part5.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 1.8 | 2 | D2: ACC 1051 | 0 | 0 | 0 | 0.996 / 0.996 | 0.0 |
| part6.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 25.1 | 2 | D2: ACC 15061 | 0 | 0 | 0 | 0.998 / 0.998 | 34.3 |
| part7.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 25.4 | 2 | D2: ACC 15230 | 0 | 0 | 166 | 1.000 / 1.000 | 45.0 |
| part8.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 1.7 | 2 | D2: ACC 1001 | 0 | 0 | 0 | 0.999 / 0.999 | 0.0 |
| part9.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 2.6 | 2 | D2: ACC 1551 | 0 | 0 | 0 | 0.999 / 0.999 | 0.0 |
| part10.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 5.6 | 2 | D2: ACC 3371 | 0 | 0 | 0 | 0.997 / 0.997 | 0.0 |
| part11.csv | 2020-10-27 | Rexton → Hyundai | 2 | 1 | min | 5.4 | 2 | D2: ACC 3261 | 0 | 0 | 0 | 0.997 / 0.997 | 19.3 |

"Direct pairs" lists follower positions p for which Speed(p−1), Speed(p) and IVS(p−1) all exist. "Missing cells" counts blank speed and IVS values. "r" is the correlation of the Savitzky–Golay gap rate with the speed difference per pair (section 4). "Kept %" is the share of pair rows in the pair table.

- Nine files (part3 to part11; there is no part1 or part2), all with the same 15-column layout: Time; Speed, Lat, Lon, E, N for car 1; Speed, Lat, Lon, Alt, E, N, U for car 2; IVS1; Driver2.
- Vehicle order Rexton → Hyundai in every file. One follower.
- Metadata: ACC = 1, Distance_setting min in every file.

## 3. Time base, missing values, Driver columns

- Every file steps 0.1 s with no breaks; Time is in seconds of day (about 55,000 to 60,000 s), not from 0.
- No missing values.
- **Driver2 reads ACC in every sample of every file.** The manual-braking instances the notes mention are not visible in the Driver column.

## 4. Value ranges and gap versus speed-difference consistency

- Speed 0.00 to 41.2 m/s (leader up to 40.1 m/s): motorway speeds.
- IVS 1.46 to 137.7 m; no negative values; 166 samples over 120 m (all in part7).

**Gap check.** For each pair, the 11-sample Savitzky–Golay derivative of IVS(p−1) was compared with Speed(p−1) − Speed(p) on samples where the follower is above 1 m/s, the same check as for AstaZero. Pooled over every pair of the campaign: r = **0.9992**; median over pairs 0.9987; lowest pair 0.996; share of samples with |ṡ − Δv| > 0.2 m/s 1.3%. For comparison, AstaZero: pooled r 0.9998, every pair ≥ 0.999, 0.0% of samples over 0.2 m/s.

The gap signal is consistent with the speeds (every file r ≥ 0.996).

## 5. Sampling, interpolation and smoothing

The notes say cubic-spline interpolation to 10 Hz and no filtering. The speed increments carry most of their power above 2 Hz (median share 0.72), which fits unfiltered 10 Hz Doppler speed with measurement noise, not a series interpolated from a low rate.

**Smoothing check (data).** Share of the power of the speed increments (Welch spectrum of the first difference of speed) above 2 Hz, per car and file: median 0.7218. AstaZero: 0.0049. Spline interpolation from 3 to 5 Hz leaves almost no power above about 2 Hz; unfiltered 10 Hz GNSS Doppler speed leaves a lot (white measurement noise). The check cannot separate interpolation from low-pass filtering: AstaZero, downsampled from more than 100 Hz, is as quiet above 2 Hz as the spline-interpolated campaigns. It is reported as a description, not as a rule.

## 6. Pair table and drops

Rules (`Configs/data.toml`, the AstaZero rules, unchanged): gap in [0.5, 120] m; |ṡ − Δv| ≤ 0.2 m/s with ṡ from the 11-sample Savitzky–Golay filter (order 2); contiguous kept segments of at least 60 s; 60 s chunks with the tail merged. One rule is added for these files and applied first: a sample with a missing speed or gap is dropped, and any time step other than 0.1 s breaks the series (`phantomjam.load_campaign`). Acceleration and ṡ are filtered within unbroken stretches only; x_lead is integrated from the start of each stretch.

| Rule | Rows dropped | Share of pair rows |
| --- | --- | --- |
| Missing speed or gap (or too short to filter) | 0 | 0.0% |
| Gap outside [0.5, 120] m | 166 | 0.4% |
| ṡ–Δv mismatch over 0.2 m/s (SG ṡ) | 590 | 1.3% |
| Segment shorter than 60 s (357 fragments) | 30,035 | 67.9% |
| Chunk tail | 0 | 0.0% |
| **Kept** | **13,416** of 44,207 | **30.3%** |

Each sample is counted once, against the first rule that drops it. Per-file counts are in the table of section 2 and per follower in `Results/stats/casale/drop_report.json`.

The consistency rule itself drops only 590 samples (1.3%), but every flagged sample breaks a segment, and the files are short (four of nine are under 3 minutes), so most of the loss is fragments under 60 s. 70% of rows are lost.

## 7. Hours per controller type

Controller type per sample: the follower's Driver column where it exists (Human → human; ACC → ACC with the file's distance setting); otherwise the file's ACC flag (1 → ACC, 0 → human, 2 or blank → unknown). Settings map to min (shortest), max (longest) and mid (in between) as listed in `Configs/campaigns.toml`.

| Controller type | Raw follower-h (pair columns present) | Pair-table follower-h |
| --- | --- | --- |
| ACC-min | 1.23 | 0.37 |
| **Total** | **1.23** | **0.37** |

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | yes | pass |
| Speed for every car | yes | pass |
| At least three followers | at most 1 in any file | **fail** |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled) | 0.9992 | pass |

**Verdict: excluded.** One follower only, so there is no platoon and no pair beyond position 2. The gap signal is good (r 0.9992), but a string-stability analysis needs a chain of followers.
