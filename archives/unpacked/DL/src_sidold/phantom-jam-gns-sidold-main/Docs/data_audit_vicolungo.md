# Data audit: openACC Vicolungo campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/vicolungo/audit.json`) and the pair-table builder (`phantomjam.load_campaign`, `Results/stats/vicolungo/drop_report.json`). **No events, dips, depth ratios D or labels have been computed on these data.** The structure follows `Docs/data_audit.md` (AstaZero).

Raw location: `Data/raw/vicolungo/` (15 files, 76,335,385 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `Vicolungo/`.

## 1. Support files

**Vicolungo_notes.txt**
- Three days, 26 to 28.02.2019, Ispra to Vicolungo and back on public roads, at non-peak hours. **Five vehicles per trip** (seven vehicles in total).
- The leader drove manually with "occasional random deceleration and accelerations over a desired speed in a realistic way". Followers used ACC whenever possible, apart from a day of manual driving.
- Equipment: Ublox 8 GNSS; OBD only to check brake-pedal instances. "The acquired data had more or less a sampling frequency of 3-5 Hz, but cubic splines interpolation was implemented to achieve 10 Hz frequency." "Big noisy parts were removed."
- Columns as AstaZero plus VE, VN, VU. Negative IVS occurs in two files (named in the notes).

**Vicolungo_veh_specifications.csv**: Ford S-Max, Mitsubishi SpaceStar, KIA Niro, Mitsubishi Outlander PHEV, Peugeot 5008 GT Line, VW Golf E, Mini Cooper. The files name a "Peugeot(3008GTLine)", not the 5008 in the specification file.

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Per-file metadata and structure

| File | Date | Vehicle order (pos 1 → n) | N | ACC | Setting | Min | Direct pairs | Driver values (samples) | Missing cells | IVS < 0 | IVS > 120 | r min / median | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JRC-VC_260219_part2.csv | 2019-02-26 | Mitsubishi(SpaceStar) → Ford(S-Max) → VW(GolfE) → KIA(Niro) → Mitsubishi(OutlanderPHEV) | 5 | 1 | min | 9.2 | 2,3,4,5 | D1: Human 5505; D2: ACC 5505; D3: ACC 5505; D4: ACC 5505; D5: ACC 5505 | 0 | 0 | 998 | 0.642 / 0.888 | 0.0 |
| JRC-VC_260219_part3.csv | 2019-02-26 | Mitsubishi(SpaceStar) → Ford(S-Max) → VW(GolfE) → KIA(Niro) → Mitsubishi(OutlanderPHEV) | 5 | 1 | min | 2.4 | 2,3,4,5 | D1: Human 1455; D2: ACC 1455; D3: ACC 1455; D4: ACC 1455; D5: ACC 1455 | 0 | 0 | 0 | 0.068 / 0.978 | 0.0 |
| JRC-VC_260219_part4_highway.csv | 2019-02-26 | Mitsubishi(SpaceStar) → Ford(S-Max) → VW(GolfE) → KIA(Niro) → Mitsubishi(OutlanderPHEV) | 5 | 2 | min | 9.1 | 2,3,4,5 | D1: Human 5457; D2: ACC 5424, Human 33; D3: ACC 5424, Human 33; D4: ACC 5424, Human 33; D5: ACC 5424, Human 33 | 0 | 19 | 635 | -0.762 / 0.530 | 0.0 |
| JRC-VC_280219_part2.csv | 2019-02-28 | Mitsubishi(SpaceStar) → Ford(S-Max) → Peugeot(3008GTLine) → KIA(Niro) → Mini(Cooper) | 5 | 0 | min | 6.2 | 2,3,4,5 | D1: Human 3744; D2: Human 3744; D3: Human 3744; D4: Human 3744; D5: Human 3744 | 0 | 0 | 0 | 0.961 / 0.988 | 0.0 |
| JRC-VC_280219_part3.csv | 2019-02-28 | Mitsubishi(SpaceStar) → Ford(S-Max) → Peugeot(3008GTLine) → KIA(Niro) → Mini(Cooper) | 5 | 0 | min | 5.6 | 2,3,4,5 | D1: Human 3383; D2: Human 3383; D3: Human 3383; D4: Human 3383; D5: Human 3383 | 0 | 0 | 79 | 0.253 / 0.824 | 4.7 |
| JRC-VC_280219_part4_highway.csv | 2019-02-28 | Mitsubishi(SpaceStar) → Ford(S-Max) → Peugeot(3008GTLine) → KIA(Niro) → Mini(Cooper) | 5 | 0 | min | 9.3 | 2,3,4,5 | D1: Human 5556; D2: Human 5556; D3: Human 5556; D4: Human 5556; D5: Human 5556 | 0 | 0 | 0 | 0.964 / 0.997 | 0.0 |
| VC-JRC_260219_part1.csv | 2019-02-26 | Mitsubishi(SpaceStar) → Mitsubishi(OutlanderPHEV) → KIA(Niro) → VW(GolfE) → Ford(S-Max) | 5 | 2 | min | 16.8 | 2,3,4,5 | D1: Human 10097; D2: ACC 7358, Human 2739; D3: ACC 7358, Human 2739; D4: ACC 7358, Human 2739; D5: ACC 7358, Human 2739 | 0 | 43 | 207 | 0.554 / 0.769 | 3.4 |
| VC-JRC_260219_part2.csv | 2019-02-26 | Mitsubishi(SpaceStar) → Mitsubishi(OutlanderPHEV) → KIA(Niro) → VW(GolfE) → Ford(S-Max) | 5 | 1 | min | 11.8 | 2,3,4,5 | D1: Human 7062; D2: ACC 7062; D3: ACC 7062; D4: ACC 7062; D5: ACC 7062 | 0 | 0 | 0 | 0.653 / 0.787 | 5.7 |
| VC-JRC_270219_part1.csv | 2019-02-27 | Mitsubishi(SpaceStar) → KIA(Niro) → Mitsubishi(OutlanderPHEV) → Ford(S-Max) → VW(GolfE) | 5 | 2 | min | 15.3 | 2,3,4,5 | D1: Human 9158; D2: ACC 6976, Human 2182; D3: ACC 6976, Human 2182; D4: ACC 6976, Human 2182; D5: ACC 6976, Human 2182 | 0 | 0 | 416 | -0.355 / 0.933 | 0.0 |
| VC-JRC_270219_part2.csv | 2019-02-27 | Mitsubishi(SpaceStar) → KIA(Niro) → Mitsubishi(OutlanderPHEV) → Ford(S-Max) → VW(GolfE) | 5 | 1 | min | 12.1 | 2,3,4,5 | D1: Human 7242; D2: ACC 7242; D3: ACC 7242; D4: ACC 7242; D5: ACC 7242 | 0 | 0 | 0 | 0.661 / 0.871 | 7.9 |
| VC-JRC_280219_part2.csv | 2019-02-28 | Mitsubishi(SpaceStar) → Ford(S-Max) → Peugeot(3008GTLine) → KIA(Niro) → Mini(Cooper) | 5 | 2 | min | 10.0 | 2,3,4,5 | D1: Human 6005; D2: ACC 6005; D3: ACC 6005; D4: ACC 6005; D5: Human 6005 | 0 | 0 | 665 | -0.651 / 0.819 | 20.7 |
| VC-JRC_280219_part3.csv | 2019-02-28 | Mitsubishi(SpaceStar) → Ford(S-Max) → Peugeot(3008GTLine) → KIA(Niro) → Mini(Cooper) | 5 | 2 | min | 12.3 | 2,3,4,5 | D1: Human 7405; D2: ACC 7405; D3: ACC 7405; D4: ACC 7405; D5: Human 7405 | 0 | 0 | 953 | -0.586 / 0.815 | 23.2 |

"Direct pairs" lists follower positions p for which Speed(p−1), Speed(p) and IVS(p−1) all exist. "Missing cells" counts blank speed and IVS values. "r" is the correlation of the Savitzky–Golay gap rate with the speed difference per pair (section 4). "Kept %" is the share of pair rows in the pair table.

- 12 files, five cars and four direct pairs in each. Mitsubishi SpaceStar always leads. The vehicle order changes between days and directions.
- ACC flag 0 (manual) in three files of 28 Feb, 1 in four, 2 (mixed) in five. Distance_setting min everywhere.

## 3. Time base, missing values, Driver columns

- Every file steps 0.1 s with no breaks. No missing values.
- Driver1 (the leader) is Human throughout. **In the mixed files all four followers switch between ACC and Human at exactly the same samples** (for example 2,739 Human samples for each of Driver2 to Driver5 in VC-JRC_260219_part1), which looks like a file-level annotation, not a per-car one. In VC-JRC_280219_part2 and part3, Driver5 is Human throughout while cars 2 to 4 are on ACC.

## 4. Value ranges and gap versus speed-difference consistency

- Speed 0.00 to 42.8 m/s (leader up to 39.4 m/s).
- IVS −2.74 to 445 m: 62 negative samples and 3,953 over 120 m (long motorway gaps).

**Gap check.** For each pair, the 11-sample Savitzky–Golay derivative of IVS(p−1) was compared with Speed(p−1) − Speed(p) on samples where the follower is above 1 m/s, the same check as for AstaZero. Pooled over every pair of the campaign: r = **0.3565**; median over pairs 0.9153; lowest pair -0.762; share of samples with |ṡ − Δv| > 0.2 m/s 40.9%. For comparison, AstaZero: pooled r 0.9998, every pair ≥ 0.999, 0.0% of samples over 0.2 m/s.

**The gap signal often does not follow the speeds.** Within one file some pairs are fine and others are not: in VC-JRC_280219_part2 pair 3 has r = 0.999 but pair 2 has r = −0.65 with an RMS error of 8.8 m/s. Negative correlations of this size mean the IVS column and the speed difference describe different things in those stretches: cars out of the listed order, or IVS taken between the wrong cars. 41% of samples are more than 0.2 m/s off.

## 5. Sampling, interpolation and smoothing

Interpolated from 3–5 Hz to 10 Hz with cubic splines (notes). The speed increments carry almost no power above 2 Hz (median share 0.0006).

**Smoothing check (data).** Share of the power of the speed increments (Welch spectrum of the first difference of speed) above 2 Hz, per car and file: median 0.0006. AstaZero: 0.0049. Spline interpolation from 3 to 5 Hz leaves almost no power above about 2 Hz; unfiltered 10 Hz GNSS Doppler speed leaves a lot (white measurement noise). The check cannot separate interpolation from low-pass filtering: AstaZero, downsampled from more than 100 Hz, is as quiet above 2 Hz as the spline-interpolated campaigns. It is reported as a description, not as a rule.

## 6. Pair table and drops

Rules (`Configs/data.toml`, the AstaZero rules, unchanged): gap in [0.5, 120] m; |ṡ − Δv| ≤ 0.2 m/s with ṡ from the 11-sample Savitzky–Golay filter (order 2); contiguous kept segments of at least 60 s; 60 s chunks with the tail merged. One rule is added for these files and applied first: a sample with a missing speed or gap is dropped, and any time step other than 0.1 s breaks the series (`phantomjam.load_campaign`). Acceleration and ṡ are filtered within unbroken stretches only; x_lead is integrated from the start of each stretch.

| Rule | Rows dropped | Share of pair rows |
| --- | --- | --- |
| Missing speed or gap (or too short to filter) | 0 | 0.0% |
| Gap outside [0.5, 120] m | 4,170 | 1.4% |
| ṡ–Δv mismatch over 0.2 m/s (SG ṡ) | 114,166 | 39.6% |
| Segment shorter than 60 s (4503 fragments) | 152,194 | 52.8% |
| Chunk tail | 0 | 0.0% |
| **Kept** | **17,746** of 288,276 | **6.2%** |

Each sample is counted once, against the first rule that drops it. Per-file counts are in the table of section 2 and per follower in `Results/stats/vicolungo/drop_report.json`.

6.2% of pair rows survive (0.49 follower-hours).

## 7. Hours per controller type

Controller type per sample: the follower's Driver column where it exists (Human → human; ACC → ACC with the file's distance setting); otherwise the file's ACC flag (1 → ACC, 0 → human, 2 or blank → unknown). Settings map to min (shortest), max (longest) and mid (in between) as listed in `Configs/campaigns.toml`.

| Controller type | Raw follower-h (pair columns present) | Pair-table follower-h |
| --- | --- | --- |
| ACC-min | 5.68 | 0.48 |
| human | 2.33 | 0.02 |
| **Total** | **8.01** | **0.49** |

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | yes | pass |
| Speed for every car | yes | pass |
| At least three followers | at most 4 in any file | pass |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled) | 0.3565 | **fail** |

**Verdict: excluded.** Five-car platoons, but the gap signal is badly inconsistent with the speeds (pooled r 0.36; negative in four pairs).
