# Data audit: openACC AstaZero campaign

Sections 1–4 were written from a full scan of the raw files before the parser existed. Sections 5–8 are filled in by the parser, the split code and the statistics code. No events, depth ratios D or labels have been computed on these data.

Raw location: `Data/raw/astazero/` (13 files, 100,488,029 bytes). Source: JRC openACC, AstaZero campaign (link in README).

## 1. Support files

**AstaZero_notes.txt**
- Two test days, 04.07.2019 and 05.07.2019, on the AstaZero Rural road (about 5.7 km). Five vehicles of four makes, all different models.
- Measured with OxTS RT-Range S (differential GNSS) at more than 100 Hz, then downsampled to 10 Hz.
- "In all the tests, the leading vehicle is the same and it is driven with the ACC enabled." "Followers were driving with ACC on apart from two laps where manual driving situations were tested."
- There are two driving patterns: constant-speed platooning, and perturbations ("deceleration to a new desired speed") from an equilibrium point.
- Units: Time s (a common time frame for all vehicles); Speed m/s ("Raw Speed (Doppler)"); Lat and Lon in **radians**; Alt m; E, N, U in m in a local ENU plane with a common centre for all vehicles.
- **IVS**: "Inter Vehicle Spacing computed from Differential GNSS data after bumper to bumper correction (m)". "IVS1 denotes IVS between vehicle 1 and vehicle 2, etc."
- **Driver**: "Human" for manual driving, "ACC" for ACC driving.
- Metadata: ACC = 0 means the whole experiment was driven manually and 1 means the whole experiment was on ACC. Distance_setting is min, max or none (manual).

**AstaZero_veh_specifications.csv**: Audi A8 (210 kW, diesel ICE, 2018), Tesla Model 3 (150 kW, BEV, 79 kWh, 2019), BMW X5 (195 kW, diesel, 2018), Mercedes A Class (165 kW, gasoline, 2019), Audi A6 (150 kW, diesel, 2018). There are no vehicle lengths, so the bumper correction cannot be checked independently.

**copyright.txt**: (c) European Union 1995–2026. Licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated. The project must cite the source and say that the data were filtered and resampled into a pair table.

## 2. Per-file metadata and structure

All 10 platoon files have five metadata rows and then a 45-column header that is **identical to platoon3's**: Time; Speed, Lat, Lon, Alt, E, N, U for cars 1–5; Driver1–5; IVS1–4. Every column parses as float except Driver.

| File | Date | Vehicle order (pos 1 → 5) | N | ACC | Setting | Rows | Time (s) | Duration (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASta_040719_platoon3 | 4 7 2019 | Audi(A8) → Tesla(Model3) → BMW(X5) → Audi(A6) → Mercedes(AClass) | 5 | 0 | none | 15770 | 1.0–1577.9 | 26.3 |
| ASta_040719_platoon4 | 4 7 2019 | Audi(A8) → Tesla(Model3) → BMW(X5) → Audi(A6) → Mercedes(AClass) | 5 | 1 | max | 12293 | 1.0–1230.2 | 20.5 |
| ASta_040719_platoon5 | 4 7 2019 | Audi(A8) → Audi(A6) → BMW(X5) → Mercedes(AClass) → Tesla(Model3) | 5 | 1 | min | 12470 | 1.0–1247.9 | 20.8 |
| ASta_040719_platoon6 | 4 7 2019 | Audi(A8) → Audi(A6) → BMW(X5) → Mercedes(AClass) → Tesla(Model3) | 5 | 1 | min | 11757 | 1.0–1176.6 | 19.6 |
| ASta_040719_platoon7 | 4 7 2019 | Audi(A8) → Tesla(Model3) → BMW(X5) → Audi(A6) → Mercedes(AClass) | 5 | 1 | min | 9227 | 1.0–923.6 | 15.4 |
| ASta_040719_platoon8 | 4 7 2019 | Audi(A8) → Tesla(Model3) → BMW(X5) → Audi(A6) → Mercedes(AClass) | 5 | 1 | min | 9436 | 1.0–944.5 | 15.7 |
| ASta_040719_platoon9 | 4 7 2019 | Audi(A8) → Tesla(Model3) → BMW(X5) → Audi(A6) → Mercedes(AClass) | 5 | 1 | min | 9055 | 1.0–906.4 | 15.1 |
| ASta_040719_platoon10 | 4 7 2019 | Audi(A8) → Audi(A6) → BMW(X5) → Mercedes(AClass) → Tesla(Model3) | 5 | 0 | none | 12433 | 1.0–1244.2 | 20.7 |
| ASta_050719_platoon1 | 5 7 2019 | Audi(A8) → Mercedes(AClass) → BMW(X5) → Tesla(Model3) → Audi(A6) | 5 | 1 | min | 19840 | 1.0–1984.9 | 33.1 |
| ASta_050719_platoon2 | 5 7 2019 | Audi(A8) → Mercedes(AClass) → BMW(X5) → Tesla(Model3) → Audi(A6) | 5 | 1 | min | 22635 | 1.0–2264.4 | 37.7 |

Total: 134,916 rows = 3.75 h of platoon time, which is 14.99 follower-hours (4 followers per row).

Observations:
- **Run modes match the expected layout exactly.** Manual: platoon3 and platoon10 (4 Jul). ACC-max: platoon4 (4 Jul) only. ACC-min: platoon5–9 (4 Jul) and platoon1–2 (5 Jul).
- **Audi(A8) leads in every file. BMW(X5) is always at position 3.** The other three vehicles change positions between runs. Leave-one-vehicle-out has only four follower folds, and for BMW the fold is the same as leaving out position 3.
- The metadata rows of platoon3 and platoon10 have no trailing commas on the Distance_setting line, unlike the others. The parser strips empty fields.
- Vehicle names are written without a space ("Audi(A8)"); the specifications file writes "Audi (A8)".

## 3. Time base, NaNs, Driver columns

- **Time step:** every file starts at 1.0 s and steps 0.1 s. There are no gaps and no repeats: the largest deviation from 0.1 s is under 1e-9 s, which is floating-point accumulation (for example 1244.2000000000012). The parser uses round(t, 1).
- **NaNs:** none, in any column of any file.
- **Driver columns** (each column holds one value through the whole file):

| Files | Driver1 | Driver2–5 |
| --- | --- | --- |
| platoon3, platoon10 (manual, ACC = 0) | ACC | Human |
| all other files (ACC = 1) | ACC | ACC |

  **The leader shows ACC in the manual files.** This agrees with the notes ("the leading vehicle … is driven with the ACC enabled"). The ACC = 0 metadata flag describes the followers only. Controller type is therefore taken per follower from its Driver column, with the Distance_setting giving min or max for ACC. In every file this agrees with the file-level metadata.

## 4. Value ranges

IVS (m) min–max per gap, and the count of samples over 120 m. No IVS value is negative and none is below 0.5 m. The smallest is 1.18 m (platoon3 IVS2), recorded at near-standstill.

| File | IVS1 | IVS2 | IVS3 | IVS4 | n > 120 m |
| --- | --- | --- | --- | --- | --- |
| platoon3 | 3.46–124.5 | 1.18–81.4 | 3.90–99.9 | 8.91–54.6 | 96 |
| platoon4 | 6.23–59.7 | 3.26–67.8 | 4.61–96.6 | 3.63–72.5 | 0 |
| platoon5 | 3.27–47.9 | 2.85–80.0 | 1.75–49.9 | 1.44–61.8 | 0 |
| platoon6 | 3.26–41.1 | 3.30–41.2 | 2.33–47.0 | 1.24–48.9 | 0 |
| platoon7 | 4.32–40.1 | 2.37–45.5 | 2.91–55.8 | 3.09–50.4 | 0 |
| platoon8 | 4.19–59.8 | 1.26–61.9 | 3.10–117.1 | 2.34–51.2 | 0 |
| platoon9 | 15.73–33.3 | 11.90–54.5 | 11.57–57.3 | 7.42–45.8 | 0 |
| platoon10 | 4.09–100.2 | 2.00–89.3 | 1.68–57.4 | 1.63–110.9 | 0 |
| 050719 platoon1 | 3.12–30.4 | 2.61–38.4 | 3.14–61.7 | 3.19–105.8 | 0 |
| 050719 platoon2 | 3.05–32.3 | 2.91–57.7 | 1.59–34.1 | 2.26–54.1 | 0 |

Speed (m/s) min–max per car, and the count of samples under 1 m/s (all cars). No speed is negative. Every file except platoon9 contains standstill periods, presumably lap ends. Speeds stay at or below 19.8 m/s for the leader on 5 Jul.

| File | Car 1 | Car 2 | Car 3 | Car 4 | Car 5 | n < 1 m/s |
| --- | --- | --- | --- | --- | --- | --- |
| platoon3 | 0.01–25.0 | 0.01–25.7 | 0.01–25.0 | 1.80–26.1 | 3.83–26.2 | 173 |
| platoon4 | 0.01–25.0 | 0.01–25.4 | 0.01–26.9 | 0.02–27.6 | 0.55–27.9 | 394 |
| platoon5 | 0.01–27.7 | 0.01–29.7 | 0.00–32.7 | 0.01–33.8 | 0.00–34.5 | 784 |
| platoon6 | 0.01–27.7 | 0.01–29.0 | 0.01–31.1 | 0.00–31.9 | 0.01–33.6 | 1026 |
| platoon7 | 0.01–27.6 | 0.00–29.1 | 0.01–31.6 | 0.01–33.3 | 0.01–34.3 | 682 |
| platoon8 | 0.01–27.7 | 0.00–30.1 | 0.00–32.4 | 0.00–33.2 | 0.00–34.4 | 922 |
| platoon9 | 14.09–25.2 | 11.79–25.9 | 6.82–28.8 | 2.60–30.1 | 2.20–29.8 | 0 |
| platoon10 | 0.01–27.7 | 0.00–28.7 | 0.00–29.2 | 0.00–29.1 | 0.01–29.7 | 1066 |
| 050719 platoon1 | 0.01–19.7 | 0.00–20.4 | 0.00–22.6 | 0.00–23.4 | 0.00–25.2 | 2109 |
| 050719 platoon2 | 0.01–19.8 | 0.00–20.4 | 0.00–25.1 | 0.00–24.4 | 0.00–26.0 | 2237 |

**IVS definition check (raw signals, not trusted from the notes).** Per file and gap i, the 11-sample Savitzky–Golay derivative of IVS i was compared with Speed_i − Speed_{i+1} (samples with follower speed > 1 m/s). Correlation is 0.999–1.000 in all 40 gaps, with RMSE 0.014–0.042 m/s. So IVS i is the gap of car i+1 behind car i, and Δv = v_leader − v carries the right sign. The ENU centre distance minus IVS is a constant for each vehicle pair, 3.8–5.7 m. That is the same for every file with the same order, which fits a fixed bumper-to-bumper (antenna-offset) correction.

**Nothing in the files contradicts the expected layout.**

## 5. Pair table and drops (`phantomjam.load_openacc`, `Configs/data.toml`)

`Data/processed/pairs.parquet` holds **539,147 rows** (one per follower per 0.1 s, 99.90% of 539,664) in **867 chunks**. Rules are applied in this order, and each sample is counted once, against the first rule that drops it:

1. gap outside [0.5, 120] m
2. ṡ–Δv inconsistency: |ṡ − Δv| > 0.2 m/s, with ṡ from the same 11-sample Savitzky–Golay filter as a (absolute reading, the default since 21 Nov 2026)
3. contiguous kept segment shorter than 60 s
4. chunk tail (none with the default `tail = "merge"`, where the remainder under 60 s is appended to the previous chunk, so chunks are 60 to under 120 s)

Rows per file, summed over the four followers:

| File | Pair rows | Gap range | Consistency | Short fragment | Kept | Short fragments (n) | Short-fragment time (s) | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 040719_platoon3 | 63080 | 96 | 40 | 0 | 62944 | 0 | 0.0 | 99.78 |
| 040719_platoon4 | 49172 | 0 | 0 | 0 | 49172 | 0 | 0.0 | 100.00 |
| 040719_platoon5 | 49880 | 0 | 25 | 175 | 49680 | 1 | 17.5 | 99.60 |
| 040719_platoon6 | 47028 | 0 | 3 | 0 | 47025 | 0 | 0.0 | 99.99 |
| 040719_platoon7 | 36908 | 0 | 0 | 0 | 36908 | 0 | 0.0 | 100.00 |
| 040719_platoon8 | 37744 | 0 | 0 | 0 | 37744 | 0 | 0.0 | 100.00 |
| 040719_platoon9 | 36220 | 0 | 0 | 0 | 36220 | 0 | 0.0 | 100.00 |
| 040719_platoon10 | 49732 | 0 | 18 | 0 | 49714 | 0 | 0.0 | 99.96 |
| 050719_platoon1 | 79360 | 0 | 21 | 0 | 79339 | 0 | 0.0 | 99.97 |
| 050719_platoon2 | 90540 | 0 | 25 | 114 | 90401 | 1 | 11.4 | 99.85 |
| **Total** | **539664** | **96** | **132** | **289** | **539147** | **2** | **28.9** | **99.90** |

Per-follower counts are in `Results/stats/drop_report.json`. The two short fragments are both at position 2 (platoon5 and 050719_platoon2). The 96 gap drops are all IVS1 > 120 m in platoon3.

### 5.1 The 0.2 consistency rule under four readings

**Decision (21 Nov 2026): the absolute reading with SG ṡ is the default.** The relative reading, |ṡ − Δv| > 0.2·max(|Δv|, 0.5 m/s), stays in the config under `[consistency.relative_reference]` for reference only. Its 0.5 m/s floor is not part of the default rule.

The table shows the share of gap-valid samples dropped by the consistency rule alone. ṡ comes either from the 11-sample Savitzky–Golay derivative or from a raw central difference.

| File | SG, absolute (**default**) | SG, relative (reference) | raw diff, relative | raw diff, absolute |
| --- | --- | --- | --- | --- |
| 040719_platoon3 | 0.064% | 0.459% | 0.621% | 0.106% |
| 040719_platoon4 | 0.000% | 0.051% | 0.092% | 0.004% |
| 040719_platoon5 | 0.050% | 0.301% | 0.369% | 0.104% |
| 040719_platoon6 | 0.006% | 0.079% | 0.113% | 0.021% |
| 040719_platoon7 | 0.000% | 0.051% | 0.060% | 0.000% |
| 040719_platoon8 | 0.000% | 0.172% | 0.180% | 0.000% |
| 040719_platoon9 | 0.000% | 0.050% | 0.072% | 0.000% |
| 040719_platoon10 | 0.036% | 0.103% | 0.070% | 0.032% |
| 050719_platoon1 | 0.026% | 0.117% | 0.145% | 0.050% |
| 050719_platoon2 | 0.028% | 0.139% | 0.159% | 0.049% |

The direct losses are small under every reading. What differs is fragmentation, because each flagged sample breaks a segment and every piece under 60 s is then dropped:

| Reading | Human: fragments, time lost, kept h | ACC-min: fragments, time lost, kept h | ACC-max: fragments, time lost, kept h |
| --- | --- | --- | --- |
| SG, absolute (**default**) | 0, 0 s, 3.129 h | 2, 29 s, 10.481 h | 0, 0 s, 1.366 h |
| SG, relative (reference) | 37, 629 s, 2.947 h | 31, 542 s, 10.327 h | 1, 1 s, 1.365 h |
| raw diff, relative | 101, 1106 s, 2.812 h | 58, 788 s, 10.255 h | 4, 3 s, 1.364 h |
| raw diff, absolute | 4, 89 s, 3.104 h | 14, 310 s, 10.401 h | 0, 0 s, 1.366 h |

Notes:
- Raw differencing adds much less noise than the 0.28 m/s expected for 2 cm IVS noise. The SG–raw difference is small, so the IVS series is probably already smooth (it is downsampled from more than 100 Hz).
- Under the relative reading, most flags were 0.1–0.2 m/s mismatches at |Δv| ≈ 0.3–0.8 m/s, where its limit (0.06–0.16 m/s) is tighter than 0.2 m/s. That reading cost 6% of human time, mostly platoon3 position 2. The absolute reading costs none.

### 5.2 Fragments and time per controller type (default reading)

| Type | Raw follower-h | After gap + consistency | After fragment rule (pair table) | Fragments < 60 s | Their total time |
| --- | --- | --- | --- | --- | --- |
| human | 3.134 | 3.129 | 3.129 | 0 | 0 s |
| ACC-min | 10.491 | 10.489 | 10.481 | 2 | 29 s |
| ACC-max | 1.366 | 1.366 | 1.366 | 0 | 0 s |

The 60 s minimum-fragment rule (`chunks.min_fragment_s`) now removes 29 s in all. Time per controller type is essentially the raw time.

## 6. Split options (`phantomjam.splits`, `Configs/splits/`)

Splits are assigned per chunk, so no chunk crosses a split. Constraints:
- 5 Jul holds only ACC-min runs.
- ACC-max is one run (platoon4).
- Manual driving is two runs, both on 4 Jul.

**Suggested for the prereg (☐, not agreed):** option 4 (`by_run_time_blocks`) as the primary split, because it is the only option that tests all three controller types without the test slowdowns appearing in training. Option 3 (`lovo` also tests all three, but neighbouring pairs share the held-out car's slowdowns, so it is reported separately).

Pair rows per type (÷ 36,000 gives follower-hours):

**Option 1, by run** (`by_run.toml`). Test: platoon10 (human), platoon9 (ACC-min, 4 Jul), 050719_platoon1 (ACC-min, 5 Jul). Val: platoon8. Train: the rest. ACC-max cannot be tested.

| Type | train | val | test |
| --- | --- | --- | --- |
| human | 62944 | 0 | 49714 |
| ACC-min | 224014 | 37744 | 115559 |
| ACC-max | 49172 | 0 | 0 |

**Option 2, by day** (`by_day.toml`). Train on 4 Jul, test on 5 Jul. This tests ACC-min only, and only for a new day and vehicle order (A8, Mercedes, BMW, Tesla, A6, which never occurs on 4 Jul).

| Type | train | test |
| --- | --- | --- |
| human | 112658 | 0 |
| ACC-min | 207577 | 169740 |
| ACC-max | 49172 | 0 |

**Option 3, leave one follower vehicle out** (`lovo.toml`, four folds). Every type is tested. The held-out vehicle's leader and follower are in train at the same times, so a platoon-wide perturbation is seen in train through the neighbouring pairs. **With the A8 always leading and the BMW always third, the BMW fold is also the position-3 fold.** Vehicle and position effects cannot be separated for that fold.

| Held-out vehicle | human train / test | ACC-min train / test | ACC-max train / test |
| --- | --- | --- | --- |
| Audi(A6) | 84477 / 28181 | 283092 / 94225 | 36879 / 12293 |
| BMW(X5) (= position 3) | 84455 / 28203 | 282897 / 94420 | 36879 / 12293 |
| Mercedes(AClass) | 84460 / 28198 | 283056 / 94261 | 36879 / 12293 |
| Tesla(Model3) | 84582 / 28076 | 282906 / 94411 | 36879 / 12293 |

**Option 4, by run plus time blocks** (`by_run_time_blocks.toml`; the suggested primary). Option 1, plus platoon4 split in time: its last 30% goes to test. Train chunks must end at least 60 s before the cut and test chunks start at or after it; chunks in between are excluded. **This is a weaker test than a held-out run**: same run, day, vehicle order and calibration, adjacent in time. The manual runs stay held out whole (platoon10 is in test). The config takes a list, so platoon3 can be block-split too if needed.

| Type | train | val | test | excluded (buffer) |
| --- | --- | --- | --- | --- |
| human | 62944 | 0 | 49714 | 0 |
| ACC-min | 224014 | 37744 | 115559 | 0 |
| ACC-max | 31200 | 0 | 13172 | 4800 |

## 7. Time per controller type vs openACC Table 4

| | Table 4 (h) | In these files (h) |
| --- | --- | --- |
| Human | 3.12 | 3.13 follower-h (2 runs × 4 followers) |
| ACC | 15.59 | 11.86 ACC-follower-h; **15.60** counting the leader too (ACC in all 10 runs, 3.75 h) |

The files appear to hold all of Table 4's AstaZero time. Table 4's ACC figure appears to count every ACC-driven vehicle, including the leader in the manual runs. The pair table keeps 3.13 h human, 10.48 h ACC-min and 1.37 h ACC-max follower time.

## 8. Speed statistics (`phantomjam.stats`, `Results/stats/stats.json`)

### 8.1 Speed SD (follower v over the pair table)

| | Rows | Mean v (m/s) | Speed SD, pooled (m/s) | Within-chunk SD (m/s) |
| --- | --- | --- | --- | --- |
| Overall | 539147 | 18.32 | **4.86** | 3.56 |
| human | 112658 | 18.34 | 4.51 | 3.01 |
| ACC-min | 377317 | 18.26 | 5.04 | **3.77** |
| ACC-max | 49172 | 18.66 | 4.18 | 3.08 |

"Within-chunk SD" is the RMS deviation from each chunk's mean speed. It leaves out speed changes between chunks (lap-to-lap set-speed changes, stops).

**Suggested noise reference for the prereg (☐, not agreed): the ACC-min within-chunk SD, 3.77 m/s.** The noise audit runs on ACC-min only, and the pooled SD includes the switches between speed levels. The η grid in m/s:

| η (% of SD) | 0 | 2 | 3.5 | 5 | 7 | 10 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ACC-min within-chunk (3.77 m/s), **suggested** | 0 | 0.075 | 0.132 | 0.188 | 0.264 | 0.377 | 0.565 |
| ACC-min pooled (5.04 m/s) | 0 | 0.101 | 0.176 | 0.252 | 0.353 | 0.504 | 0.755 |

`stats.json` also lists the grid for the other types and the overall SD.

### 8.2 Gap band per speed bin, and near-equilibrium share

**Bin width: 2 m/s** (kept).
- It matches the proposed event depth (a dip of at least 2 m/s), so a dip moves a sample by about one bin.
- Driving is concentrated in 12–30 m/s, where every type has at least 1,000 rows per 2 m/s bin in almost every bin.
- The ACC-min median gap changes by only about 1–2 m per bin while the 5–95% band is 8–27 m wide, so finer bins would add noise rather than resolution.
- With 1 m/s bins, every human and ACC-max bin between 2 and 14 m/s would be sparse.

**Sparse bins** have fewer than 600 rows (60 s of follower time) for that controller type. **Margin curves exclude them, and every margin-curve figure or table says so.** The excluded bins (also in `stats.json` under `sparse_bins_excluded_from_margin_curves`) are:

| Curve | Excluded bins (m/s) |
| --- | --- |
| human | 2–4, 4–6, 6–8, 8–10, 10–12 |
| ACC-min | 34–36 |
| ACC-max | 0–2, 2–4, 4–6, 6–8, 8–10, 10–12, 12–14 |
| all types pooled | 34–36 |

ACC-max has no data above 28 m/s, and human has none above 30 m/s.

**Near-equilibrium definition (proposal):** v ≥ 2 m/s, |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s in a row within one chunk. The v ≥ 2 m/s condition excludes standstill, which would otherwise meet the definition trivially. Overall share: 0.38 (human 0.27, ACC-min 0.39, ACC-max 0.57).

| Speed bin (m/s) | All: n | All: 5–95% gap (m) | Human | ACC-min | ACC-max | Near-eq share (all / human / min / max) |
| --- | --- | --- | --- | --- | --- | --- |
| 0-2 | 8095 | 1.7–6.3 | 1.7–7.1 (n 1050) | 1.7–5.8 (n 6729) | 3.3–8.6 (n 316, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 2-4 | 1298 | 4.7–16.3 | 3.9–22.1 (n 160, **sparse**) | 4.7–16.0 (n 1021) | 5.7–15.1 (n 117, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 4-6 | 1355 | 7.0–22.1 | 7.6–28.6 (n 214, **sparse**) | 6.9–17.5 (n 1055) | 10.3–19.2 (n 86, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 6-8 | 1947 | 8.0–27.5 | 10.6–35.0 (n 224, **sparse**) | 7.8–21.1 (n 1646) | 13.5–23.9 (n 77, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 8-10 | 3718 | 9.1–27.1 | 13.0–41.7 (n 206, **sparse**) | 8.9–21.5 (n 3461) | 16.5–27.5 (n 51, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 10-12 | 7469 | 10.2–25.4 | 14.1–42.7 (n 333, **sparse**) | 10.2–23.0 (n 7068) | 19.4–33.0 (n 68, **sparse**) | 0.00 / 0.00 / 0.00 / 0.00 |
| 12-14 | 57837 | 14.3–25.5 | 15.6–30.3 (n 11021) | 13.9–21.8 (n 46699) | 23.6–43.9 (n 117, **sparse**) | 0.54 / 0.41 / 0.58 / 0.00 |
| 14-16 | 54241 | 14.7–52.8 | 18.4–54.7 (n 18134) | 13.8–25.3 (n 30373) | 34.8–57.8 (n 5734) | 0.26 / 0.25 / 0.21 / 0.53 |
| 16-18 | 115704 | 17.2–58.5 | 23.2–62.4 (n 35683) | 16.1–26.8 (n 53539) | 37.3–59.4 (n 26482) | 0.47 / 0.38 / 0.37 / 0.79 |
| 18-20 | 152748 | 18.5–36.5 | 24.0–61.8 (n 12679) | 18.4–26.3 (n 139064) | 36.5–73.9 (n 1005) | 0.55 / 0.26 / 0.58 / 0.00 |
| 20-22 | 37322 | 19.3–58.5 | 26.7–82.4 (n 6071) | 18.9–33.8 (n 30088) | 41.4–80.2 (n 1163) | 0.08 / 0.03 / 0.09 / 0.00 |
| 22-24 | 24523 | 20.3–86.2 | 32.1–93.2 (n 10950) | 18.4–44.9 (n 8895) | 50.0–86.6 (n 4678) | 0.08 / 0.10 / 0.01 / 0.17 |
| 24-26 | 32245 | 21.1–85.5 | 35.7–87.2 (n 8392) | 20.3–41.4 (n 16258) | 48.5–88.9 (n 7595) | 0.29 / 0.25 / 0.25 / 0.43 |
| 26-28 | 25475 | 22.9–80.1 | 33.4–91.3 (n 6123) | 22.2–41.1 (n 17669) | 57.9–93.2 (n 1683) | 0.23 / 0.07 / 0.31 / 0.00 |
| 28-30 | 10165 | 24.8–73.5 | 36.5–98.3 (n 1418) | 24.6–46.3 (n 8747) | – | 0.04 / 0.00 / 0.05 / – |
| 30-32 | 2962 | 28.5–55.4 | – | 28.5–55.4 (n 2962) | – | 0.00 / – / 0.00 / – |
| 32-34 | 1817 | 33.7–64.1 | – | 33.7–64.1 (n 1817) | – | 0.00 / – / 0.00 / – |
| 34-36 | 226 | 39.9–53.4 | – | 39.9–53.4 (n 226, **sparse**) | – | 0.00 / – / 0.00 / – |

Speeds above 30 m/s occur only in ACC-min runs on 4 Jul (platoon5–9), at positions 3–5. The leader never goes above 27.7 m/s.

## 9. Data-quality exclusion rules and smoothing check (added 24 Nov 2026)

The pre-registration (`Docs/prereg.md`) applies the same data-quality rules to every openACC campaign (`phantomjam.audit_campaign`, `Results/stats/astazero/audit.json`). AstaZero:

| Rule | AstaZero | Result |
| --- | --- | --- |
| Gap column present | IVS1–IVS4 in every file | pass |
| Speed for every car | Speed1–Speed5 in every file | pass |
| At least three followers | four in every file | pass |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled, follower speed > 1 m/s) | 0.9998 (every pair ≥ 0.999) | pass |

**Smoothing check.** The share of the power of the speed increments above 2 Hz is 0.0049 (median over cars and files). That is as low as in the campaigns interpolated with splines from 3 to 5 Hz (Cherasco 0.0011, Vicolungo 0.0006, ZalaZONE 0.0001) and far below the unfiltered 10 Hz GNSS campaigns (Casale 0.72, JRC low speed 0.76). The AstaZero notes say only that the >100 Hz OxTS data were downsampled to 10 Hz; the data suggest the downsampling included low-pass filtering, or that speed noise is very small. Either way, the AstaZero speeds are smooth above 2 Hz, so "AstaZero only" for the noise audit rests on how the campaigns were processed (as published), not on a difference this check can see.

The pair table now lives at `Data/processed/astazero/pairs.parquet` (moved from `Data/processed/pairs.parquet` on 24 Nov 2026; rebuilt from the raw files with identical counts, 539,147 rows, and identical statistics).

Audits of the other six campaigns: `Docs/data_audit_<campaign>.md`.
