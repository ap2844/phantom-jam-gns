# Data audit: openACC Cherasco campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/cherasco/audit.json`) and the pair-table builder (`phantomjam.load_campaign`, `Results/stats/cherasco/drop_report.json`). **No events, dips, depth ratios D or labels have been computed on these data.** The structure follows `Docs/data_audit.md` (AstaZero).

Raw location: `Data/raw/cherasco/` (14 files, 69,940,184 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `Cherasco/`.

## 1. Support files

**Cherasco_notes.txt**
- Two days, 30.08.2018 and 24.09.2018, on public freeways between Ispra and Cherasco, northern Italy, at non-peak hours. **Two or three vehicles** per trip.
- The leader drove manually "and perform[ed] occasional random deceleration and accelerations over a desired speed in a realistic way". Followers used ACC "whenever possible", apart from a day of manual driving.
- Equipment: Ublox 8 GNSS; OBD only to check brake-pedal instances. "The acquired data had more or less a sampling frequency of 3-5 Hz, but cubic splines interpolation was implemented to achieve 10 Hz frequency." "Big noisy parts were removed."
- Columns as AstaZero, plus VE, VN, VU (ENU velocity components). One sub-trip (Cher-JRC_240918_rec1) was recorded with a different protocol and lacks Alt, U and the velocity components.
- The notes list six files in which IVS is sometimes negative.

**Cherasco_veh_specifications.csv**: Fiat 500X, Volvo XC40, VW Polo, Hyundai Ioniq hybrid. No vehicle lengths.

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Per-file metadata and structure

| File | Date | Vehicle order (pos 1 → n) | N | ACC | Setting | Min | Direct pairs | Driver values (samples) | Missing cells | IVS < 0 | IVS > 120 | r min / median | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cher-JRC_240918_rec1_part1_highway.csv | 2018-09-24 | Fiat(500X) → Hyundai(Ioniqhybrid) → Volvo(XC40) | 3 | 2 | min | 67.7 | 2,3 | D1: Human 40600; D2: ACC 38711, Human 1889; D3: ACC 39906, Human 694 | 0 | 297 | 54 | 0.570 / 0.660 | 0.0 |
| Cher-JRC_240918_rec1_part2.csv | 2018-09-24 | Fiat(500X) → Hyundai(Ioniqhybrid) → Volvo(XC40) | 3 | 2 | min | 13.4 | 2,3 | D1: Human 8054; D2: ACC 7151, Human 903; D3: ACC 7873, Human 181 | 0 | 0 | 0 | 0.555 / 0.590 | 0.0 |
| Cher-JRC_240918_rec2_part1.csv | 2018-09-24 | Fiat(500X) → Hyundai(Ioniqhybrid) → Volvo(XC40) | 3 | 2 | min | 8.1 | 2,3 | D1: Human 4864; D2: ACC 4647, Human 217; D3: ACC 4864 | 0 | 0 | 0 | 0.744 / 0.837 | 0.0 |
| Cher-JRC_240918_rec2_part2_highway.csv | 2018-09-24 | Fiat(500X) → Hyundai(Ioniqhybrid) → Volvo(XC40) | 3 | 2 | min | 15.3 | 2,3 | D1: Human 9208; D2: Human 5472, ACC 3736; D3: ACC 9208 | 0 | 972 | 0 | 0.865 / 0.895 | 0.0 |
| JRC-Cher_3008_rec2_part1.csv | 2018-08-30 | VW(Polo) → Hyundai(Ioniqhybrid) | 2 | 2 | min | 14.1 | 2 | D1: Human 8431; D2: ACC 4222, Human 4209 | 0 | 0 | 0 | 0.926 / 0.926 | 0.0 |
| JRC-Cher_3008_rec2_part2.csv | 2018-08-30 | VW(Polo) → Hyundai(Ioniqhybrid) | 2 | 2 | min | 38.0 | 2 | D1: Human 22821; D2: ACC 12087, Human 10734 | 0 | 61 | 17 | 0.377 / 0.377 | 0.0 |
| JRC-Cher_240918_rec1_part2_highway.csv | 2018-09-24 | Fiat(500X) → Volvo(XC40) | 2 | 2 | min | 57.5 | 2 | D1: Human 34491; D2: ACC 34145, Human 346 | 0 | 3 | 0 | 0.511 / 0.511 | 3.8 |
| JRC-Cher_240918_rec2_highway.csv | 2018-09-24 | Fiat(500X) → Volvo(XC40) | 2 | 2 | min | 30.9 | 2 | D1: Human 18519; D2: Human 14300, ACC 4219 | 0 | 298 | 0 | 0.961 / 0.961 | 5.4 |
| JRC-Cher_300818_rec1_part1_highway.csv | 2018-08-30 | VW(Polo) → Hyundai(Ioniqhybrid) | 2 | 2 | min | 8.9 | 2 | D1: Human 5359; D2: ACC 4813, Human 546 | 0 | 0 | 0 | 0.761 / 0.761 | 0.0 |
| JRC-Cher_300818_rec1_part2.csv | 2018-08-30 | VW(Polo) → Hyundai(Ioniqhybrid) | 2 | 1 | min | 2.4 | 2 | D1: Human 1448; D2: ACC 1448 | 0 | 0 | 0 | 0.866 / 0.866 | 0.0 |
| JRC-Cher_300818_rec1_part3.csv | 2018-08-30 | VW(Polo) → Hyundai(Ioniqhybrid) | 2 | 2 | min | 21.0 | 2 | D1: Human 12600; D2: Human 9425, ACC 3175 | 0 | 30 | 0 | 0.952 / 0.952 | 0.0 |

"Direct pairs" lists follower positions p for which Speed(p−1), Speed(p) and IVS(p−1) all exist. "Missing cells" counts blank speed and IVS values. "r" is the correlation of the Savitzky–Golay gap rate with the speed difference per pair (section 4). "Kept %" is the share of pair rows in the pair table.

- 11 files. Four files from 24 Sep (Cher-JRC_…) have three cars (Fiat 500X → Hyundai Ioniq → Volvo XC40), so two followers; the other seven have two cars, so one follower.
- Metadata ACC = 2 (mixed) in 10 files and 1 in one; Distance_setting min everywhere.
- The metadata rows carry long runs of trailing commas; the parser drops empty fields.

## 3. Time base, missing values, Driver columns

- Every file steps 0.1 s with no breaks (Time in seconds of day).
- No missing values.
- **Driver columns change within files.** Driver1 (the leader) is Human throughout. Followers switch between ACC and Human; for example JRC-Cher_3008_rec2_part2 has 10,734 Human and 12,087 ACC samples. Controller type is therefore taken per sample.

## 4. Value ranges and gap versus speed-difference consistency

- Speed 0.00 to 46.3 m/s (leader up to 45.8 m/s).
- IVS −3.35 to 202 m: 1,661 negative samples (the notes warn of this) and 71 over 120 m.

**Gap check.** For each pair, the 11-sample Savitzky–Golay derivative of IVS(p−1) was compared with Speed(p−1) − Speed(p) on samples where the follower is above 1 m/s, the same check as for AstaZero. Pooled over every pair of the campaign: r = **0.6225**; median over pairs 0.7614; lowest pair 0.377; share of samples with |ṡ − Δv| > 0.2 m/s 44.7%. For comparison, AstaZero: pooled r 0.9998, every pair ≥ 0.999, 0.0% of samples over 0.2 m/s.

**The gap signal does not follow the speeds.** No pair reaches 0.99; per-pair r ranges from 0.377 to 0.961, and 45% of samples are more than 0.2 m/s off. The gap and the speeds come from 3–5 Hz GNSS positions and Doppler speeds that were interpolated separately; on a motorway with gaps of tens of metres, small position errors give large errors in the gap rate.

## 5. Sampling, interpolation and smoothing

Interpolated from 3–5 Hz to 10 Hz with cubic splines (notes). The speed increments carry almost no power above 2 Hz (median share 0.0011), as spline interpolation from that rate implies.

**Smoothing check (data).** Share of the power of the speed increments (Welch spectrum of the first difference of speed) above 2 Hz, per car and file: median 0.0011. AstaZero: 0.0049. Spline interpolation from 3 to 5 Hz leaves almost no power above about 2 Hz; unfiltered 10 Hz GNSS Doppler speed leaves a lot (white measurement noise). The check cannot separate interpolation from low-pass filtering: AstaZero, downsampled from more than 100 Hz, is as quiet above 2 Hz as the spline-interpolated campaigns. It is reported as a description, not as a rule.

## 6. Pair table and drops

Rules (`Configs/data.toml`, the AstaZero rules, unchanged): gap in [0.5, 120] m; |ṡ − Δv| ≤ 0.2 m/s with ṡ from the 11-sample Savitzky–Golay filter (order 2); contiguous kept segments of at least 60 s; 60 s chunks with the tail merged. One rule is added for these files and applied first: a sample with a missing speed or gap is dropped, and any time step other than 0.1 s breaks the series (`phantomjam.load_campaign`). Acceleration and ṡ are filtered within unbroken stretches only; x_lead is integrated from the start of each stretch.

| Rule | Rows dropped | Share of pair rows |
| --- | --- | --- |
| Missing speed or gap (or too short to filter) | 0 | 0.0% |
| Gap outside [0.5, 120] m | 2,467 | 1.1% |
| ṡ–Δv mismatch over 0.2 m/s (SG ṡ) | 99,698 | 43.5% |
| Segment shorter than 60 s (4182 fragments) | 124,624 | 54.4% |
| Chunk tail | 0 | 0.0% |
| **Kept** | **2,332** of 229,121 | **1.0%** |

Each sample is counted once, against the first rule that drops it. Per-file counts are in the table of section 2 and per follower in `Results/stats/cherasco/drop_report.json`.

Only 1.0% of pair rows survive (0.06 follower-hours, all ACC-min). The consistency rule drops 44% outright and the fragment rule removes almost everything else.

## 7. Hours per controller type

Controller type per sample: the follower's Driver column where it exists (Human → human; ACC → ACC with the file's distance setting); otherwise the file's ACC flag (1 → ACC, 0 → human, 2 or blank → unknown). Settings map to min (shortest), max (longest) and mid (in between) as listed in `Configs/campaigns.toml`.

| Controller type | Raw follower-h (pair columns present) | Pair-table follower-h |
| --- | --- | --- |
| ACC-min | 5.01 | 0.06 |
| human | 1.36 | 0.00 |
| **Total** | **6.36** | **0.06** |

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | yes | pass |
| Speed for every car | yes | pass |
| At least three followers | at most 2 in any file | **fail** |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled) | 0.6225 | **fail** |

**Verdict: excluded.** At most two followers, and the gap signal is far from consistent with the speeds (pooled r 0.62). Either alone excludes it.
