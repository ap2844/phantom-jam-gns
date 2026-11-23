# Data audit: openACC JRC low speed campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/jrc_low_speed/audit.json`) and the pair-table builder (`phantomjam.load_campaign`, `Results/stats/jrc_low_speed/drop_report.json`). **No events, dips, depth ratios D or labels have been computed on these data.** The structure follows `Docs/data_audit.md` (AstaZero).

Raw location: `Data/raw/jrc_low_speed/` (27 files, 21,552,767 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `JRC low speed/`.

## 1. Support files

**JRC_tests_notes.txt**
- One day, 30.09.2020, inside the JRC Ispra site. **Two or three vehicles** per test.
- Followers drove with ACC on, apart from manual braking.
- Equipment: Ublox 9 and OBD. "Very noise parts were removed from the dataseries. Cubic splines interpolation was implemented to achieve 10 Hz frequency (We interpolated the data to fill gaps up to 1 second long). Data are not filtered."
- Files are split by desired speed and time-gap setting. Distance setting is "shortest" or "second shortest".
- ACC flag: 0 manual, 1 ACC, 2 mixed; **blank means no Driver information for any follower.** The Driver column appears only where the OBD recorded it.
- "There are missing values in several files, for several drivers in different time periods."

**Veh_specifications.csv** lists Hyundai Nexo and Ford S-Max only; the files also contain a BMW that is not listed.

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Per-file metadata and structure

| File | Date | Vehicle order (pos 1 → n) | N | ACC | Setting | Min | Direct pairs | Driver values (samples) | Missing cells | IVS < 0 | IVS > 120 | r min / median | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| part1.csv | 2020-09-30 | Hyundai → Ford | 2 | blank | shortest | 6.5 | 2 | none | 1176 | 0 | 0 | 0.956 / 0.956 | 0.0 |
| part2.csv | 2020-09-30 | Hyundai → Ford | 2 | blank | second shortest | 7.2 | 2 | none | 874 | 0 | 0 | 0.994 / 0.994 | 0.0 |
| part4.csv | 2020-09-30 | Hyundai → Ford | 2 | 2 | second shortest | 5.2 | 2 | D2: ACC 2947, Human 143 | 1336 | 0 | 0 | 0.981 / 0.981 | 0.0 |
| part5.csv | 2020-09-30 | Hyundai → Ford | 2 | 2 | shortest | 5.2 | 2 | D2: ACC 2948, Human 148 | 568 | 0 | 0 | 0.990 / 0.990 | 0.0 |
| part6.csv | 2020-09-30 | Hyundai → Ford | 2 | 2 | shortest | 4.4 | 2 | D2: ACC 2494, Human 122 | 298 | 0 | 0 | 0.996 / 0.996 | 0.0 |
| part7.csv | 2020-09-30 | Hyundai → Ford | 2 | 2 | second shortest | 4.3 | 2 | D2: ACC 2498, Human 108 | 338 | 0 | 0 | 0.994 / 0.994 | 0.0 |
| part8_1.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | shortest | 2.4 | 2,3 | D2: ACC 1331, Human 115; D3: ACC 1250, Human 196 | 405 | 0 | 0 | 0.929 / 0.950 | 0.0 |
| part8_2.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 1 | shortest | 3.7 | 2,3 | D2: ACC 2196; D3: ACC 2196 | 1926 | 0 | 0 | 0.765 / 0.857 | 0.0 |
| part9_1.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | second shortest | 3.3 | 2,3 | D2: ACC 1968; D3: ACC 1755, Human 213 | 93 | 0 | 0 | 0.984 / 0.987 | 0.0 |
| part9_2.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | second shortest | 2.5 | 2,3 | D2: ACC 1437, Human 83; D3: ACC 1409, Human 111 | 933 | 0 | 0 | 0.978 / 0.984 | 0.0 |
| part11.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | second shortest | 3.4 | 2,3 | D2: ACC 1974, Human 52; D3: ACC 1901, Human 125 | 234 | 0 | 0 | 0.981 / 0.983 | 0.0 |
| part12.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | second shortest | 6.3 | 2,3 | D2: ACC 3672, Human 94; D3: ACC 3265, Human 501 | 6471 | 0 | 72 | 0.989 / 0.990 | 0.0 |
| part13_1.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 2 | second shortest | 7.2 | 2,3 | D2: ACC 4281, Human 40 | 2898 | 0 | 0 | 0.969 / 0.978 | 0.0 |
| part14_1.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 1 | shortest | 1.7 | 2,3 | D2: ACC 1016 | 0 | 0 | 0 | 0.969 / 0.982 | 0.0 |
| part15_1.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 1 | shortest | 4.4 | 2,3 | D2: ACC 2656 | 2322 | 0 | 0 | 0.956 / 0.972 | 0.0 |
| part16.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 1 | shortest | 4.4 | 2,3 | D2: ACC 2666 | 966 | 0 | 0 | 0.981 / 0.989 | 0.0 |
| part17_2.csv | 2020-09-30 | BMW → Hyundai → Ford | 3 | 1 | second shortest | 6.2 | 2,3 | D2: ACC 3713 | 1755 | 0 | 0 | 0.985 / 0.990 | 0.0 |
| part18.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | second shortest | 9.5 | 2 | D1: ACC 5536, Human 150 | 7700 | 0 | 0 | 0.972 / 0.972 | 0.0 |
| part19.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | second shortest | 3.4 | 2 | D1: ACC 1968, Human 58 | 170 | 0 | 0 | 0.981 / 0.981 | 0.0 |
| part20.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | second shortest | 6.6 | 2 | D1: ACC 3795, Human 137 | 2870 | 0 | 0 | 0.987 / 0.987 | 0.0 |
| part21_1.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | second shortest | 2.9 | 2 | none | 436 | 0 | 0 | 0.975 / 0.975 | 0.0 |
| part22_1.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | second shortest | 4.4 | 2 | none | 1424 | 0 | 0 | 0.979 / 0.979 | 0.0 |
| part23.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | shortest | 4.7 | 2 | D1: ACC 2737, Human 79 | 1172 | 0 | 0 | 0.994 / 0.994 | 0.0 |
| part24.csv | 2020-09-30 | Ford → Hyundai | 2 | blank | shortest | 4.7 | 2 | D1: ACC 2717, Human 79 | 931 | 0 | 0 | 0.993 / 0.993 | 0.0 |

"Direct pairs" lists follower positions p for which Speed(p−1), Speed(p) and IVS(p−1) all exist. "Missing cells" counts blank speed and IVS values. "r" is the correlation of the Savitzky–Golay gap rate with the speed difference per pair (section 4). "Kept %" is the share of pair rows in the pair table.

- 24 data files. Files part1 to part7 and part18 to part24 have two cars (one follower); part8_1 to part17_2 have three (BMW → Hyundai → Ford, two followers).
- ACC flag blank in 9 files, 1 in 5, 2 in 10. Settings: "shortest" (min) in 10 files, "second shortest" (mid) in 14.
- **In files part18 to part24 (Ford → Hyundai) the only Driver column is Driver1, the leader's**, so the follower's controller is not recorded per sample. With the ACC flag blank these followers are typed "unknown".

## 3. Time base, missing values, Driver columns

- Every file steps 0.1 s with no breaks.
- **37,296 missing speed or IVS cells**, spread over most files (up to 7,700 in part18), as the notes warn.
- Driver columns change within files (for example Driver3 in part12: 3,265 ACC, 501 Human).

## 4. Value ranges and gap versus speed-difference consistency

- Speed 0.00 to 16.1 m/s: low-speed tests, as the name says.
- IVS 0.01 to 127.4 m; no negative values; 72 samples over 120 m (part12).

**Gap check.** For each pair, the 11-sample Savitzky–Golay derivative of IVS(p−1) was compared with Speed(p−1) − Speed(p) on samples where the follower is above 1 m/s, the same check as for AstaZero. Pooled over every pair of the campaign: r = **0.9877**; median over pairs 0.9845; lowest pair 0.765; share of samples with |ṡ − Δv| > 0.2 m/s 11.9%. For comparison, AstaZero: pooled r 0.9998, every pair ≥ 0.999, 0.0% of samples over 0.2 m/s.

Close to the threshold but below it: pooled r 0.988, 31% of pairs at or above 0.99, 12% of samples more than 0.2 m/s off. At these low speeds the gaps are short, so the gap rate is less sensitive to position error than on a motorway.

## 5. Sampling, interpolation and smoothing

Cubic splines fill gaps up to 1 s; otherwise unfiltered (notes). The speed increments carry most of their power above 2 Hz (median share 0.76): unfiltered 10 Hz GNSS speed with measurement noise.

**Smoothing check (data).** Share of the power of the speed increments (Welch spectrum of the first difference of speed) above 2 Hz, per car and file: median 0.7551. AstaZero: 0.0049. Spline interpolation from 3 to 5 Hz leaves almost no power above about 2 Hz; unfiltered 10 Hz GNSS Doppler speed leaves a lot (white measurement noise). The check cannot separate interpolation from low-pass filtering: AstaZero, downsampled from more than 100 Hz, is as quiet above 2 Hz as the spline-interpolated campaigns. It is reported as a description, not as a rule.

## 6. Pair table and drops

Rules (`Configs/data.toml`, the AstaZero rules, unchanged): gap in [0.5, 120] m; |ṡ − Δv| ≤ 0.2 m/s with ṡ from the 11-sample Savitzky–Golay filter (order 2); contiguous kept segments of at least 60 s; 60 s chunks with the tail merged. One rule is added for these files and applied first: a sample with a missing speed or gap is dropped, and any time step other than 0.1 s breaks the series (`phantomjam.load_campaign`). Acceleration and ṡ are filtered within unbroken stretches only; x_lead is integrated from the start of each stretch.

| Rule | Rows dropped | Share of pair rows |
| --- | --- | --- |
| Missing speed or gap (or too short to filter) | 21,847 | 22.8% |
| Gap outside [0.5, 120] m | 96 | 0.1% |
| ṡ–Δv mismatch over 0.2 m/s (SG ṡ) | 8,670 | 9.0% |
| Segment shorter than 60 s (5079 fragments) | 65,210 | 68.1% |
| Chunk tail | 0 | 0.0% |
| **Kept** | **0** of 95,823 | **0.0%** |

Each sample is counted once, against the first rule that drops it. Per-file counts are in the table of section 2 and per follower in `Results/stats/jrc_low_speed/drop_report.json`.

**No pair row survives.** The files are short (most under 6 minutes), 23% of samples are missing, and the consistency flags break what remains into pieces under 60 s.

## 7. Hours per controller type

Controller type per sample: the follower's Driver column where it exists (Human → human; ACC → ACC with the file's distance setting); otherwise the file's ACC flag (1 → ACC, 0 → human, 2 or blank → unknown). Settings map to min (shortest), max (longest) and mid (in between) as listed in `Configs/campaigns.toml`.

| Controller type | Raw follower-h (pair columns present) | Pair-table follower-h |
| --- | --- | --- |
| ACC-mid | 0.74 | 0.00 |
| ACC-min | 0.58 | 0.00 |
| human | 0.05 | 0.00 |
| unknown | 0.69 | 0.00 |
| **Total** | **2.06** | **0.00** |

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | yes | pass |
| Speed for every car | yes | pass |
| At least three followers | at most 2 in any file | **fail** |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled) | 0.9877 | **fail** |

**Verdict: excluded.** At most two followers, and the gap signal is just below the consistency threshold (pooled r 0.988). The pair table is empty under the AstaZero rules.
