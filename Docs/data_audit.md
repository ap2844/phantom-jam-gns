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

`Data/processed/pairs.parquet` holds **526,981 rows** (one per follower per 0.1 s) in **824 chunks**. Rules are applied in this order, and each sample is counted once, against the first rule that drops it:

1. gap outside [0.5, 120] m
2. ṡ–Δv inconsistency (default reading: relative, ṡ from an 11-sample Savitzky–Golay filter, |Δv| floor 0.5 m/s)
3. contiguous kept segment shorter than 60 s
4. chunk tail (none with the default `tail = "merge"`, where the remainder under 60 s is appended to the previous chunk, so chunks are 60 to under 120 s)

Rows per file, summed over the four followers:

| File | Pair rows | Gap range | Consistency | Short fragment | Kept | Short fragments (n) | Short-fragment time (s) | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 040719_platoon3 | 63080 | 96 | 289 | 6089 | 56606 | 34 | 608.9 | 89.74 |
| 040719_platoon4 | 49172 | 0 | 25 | 7 | 49140 | 1 | 0.7 | 99.93 |
| 040719_platoon5 | 49880 | 0 | 150 | 1298 | 48432 | 12 | 129.8 | 97.10 |
| 040719_platoon6 | 47028 | 0 | 37 | 1649 | 45342 | 4 | 164.9 | 96.41 |
| 040719_platoon7 | 36908 | 0 | 19 | 0 | 36889 | 0 | 0.0 | 99.95 |
| 040719_platoon8 | 37744 | 0 | 65 | 531 | 37148 | 4 | 53.1 | 98.42 |
| 040719_platoon9 | 36220 | 0 | 18 | 86 | 36116 | 1 | 8.6 | 99.71 |
| 040719_platoon10 | 49732 | 0 | 51 | 203 | 49478 | 3 | 20.3 | 99.49 |
| 050719_platoon1 | 79360 | 0 | 93 | 834 | 78433 | 4 | 83.4 | 98.83 |
| 050719_platoon2 | 90540 | 0 | 126 | 1017 | 89397 | 6 | 101.7 | 98.74 |

Per-follower counts are in `Results/stats/drop_report.json`. Platoon3 position 2 (Tesla behind the A8, human) accounts for most of the platoon3 loss: 96 gap drops (IVS1 > 120 m), 235 consistency drops and 30 short fragments, 546 s in all.

### 5.1 The 0.2 consistency rule under four readings

The table shows the share of gap-valid samples dropped by the consistency rule alone. "Relative" means |ṡ − Δv| > 0.2·max(|Δv|, 0.5 m/s); "absolute" means |ṡ − Δv| > 0.2 m/s. ṡ comes either from the 11-sample Savitzky–Golay derivative or from a raw central difference.

| File | SG, relative (default) | SG, absolute | raw diff, relative | raw diff, absolute |
| --- | --- | --- | --- | --- |
| 040719_platoon3 | 0.459% | 0.064% | 0.621% | 0.106% |
| 040719_platoon4 | 0.051% | 0.000% | 0.092% | 0.004% |
| 040719_platoon5 | 0.301% | 0.050% | 0.369% | 0.104% |
| 040719_platoon6 | 0.079% | 0.006% | 0.113% | 0.021% |
| 040719_platoon7 | 0.051% | 0.000% | 0.060% | 0.000% |
| 040719_platoon8 | 0.172% | 0.000% | 0.180% | 0.000% |
| 040719_platoon9 | 0.050% | 0.000% | 0.072% | 0.000% |
| 040719_platoon10 | 0.103% | 0.036% | 0.070% | 0.032% |
| 050719_platoon1 | 0.117% | 0.026% | 0.145% | 0.050% |
| 050719_platoon2 | 0.139% | 0.028% | 0.159% | 0.049% |

The direct losses are small under every reading. What changes is fragmentation, because each flagged sample breaks a segment and every piece under 60 s is then dropped:

| Reading | Human: fragments, time lost, kept h | ACC-min: fragments, time lost, kept h | ACC-max: fragments, time lost, kept h |
| --- | --- | --- | --- |
| SG, relative (default) | 37, 629 s, 2.947 h | 31, 542 s, 10.327 h | 1, 1 s, 1.365 h |
| SG, absolute | 0, 0 s, 3.129 h | 2, 29 s, 10.481 h | 0, 0 s, 1.366 h |
| raw diff, relative | 101, 1106 s, 2.812 h | 58, 788 s, 10.255 h | 4, 3 s, 1.364 h |
| raw diff, absolute | 4, 89 s, 3.104 h | 14, 310 s, 10.401 h | 0, 0 s, 1.366 h |

Notes:
- Raw differencing adds much less noise than the 0.28 m/s expected for 2 cm IVS noise. The SG–raw difference is small, so the IVS series is probably already smooth (it is downsampled from more than 100 Hz).
- Most relative-rule flags are 0.1–0.2 m/s mismatches at |Δv| ≈ 0.3–0.8 m/s. There the relative limit (0.06–0.16 m/s) is tighter than 0.2 m/s. Whether those are measurement errors is the open decision.
- The default (SG, relative) removes **6% of human time** (3.13 → 2.95 h) and 1.6% of ACC-min time.

### 5.2 Fragments and time per controller type (default reading)

| Type | Raw follower-h | After gap + consistency | After fragment rule (pair table) | Fragments < 60 s | Their total time |
| --- | --- | --- | --- | --- | --- |
| human | 3.134 | 3.122 | 2.947 | 37 | 629 s |
| ACC-min | 10.491 | 10.477 | 10.327 | 31 | 542 s |
| ACC-max | 1.366 | 1.365 | 1.365 | 1 | 1 s |

## 6. Split options (`phantomjam.splits`, `Configs/splits/`)

Splits are assigned per chunk, so no chunk crosses a split. No split has been chosen. Constraints:
- 5 Jul holds only ACC-min runs.
- ACC-max is one run (platoon4).
- Manual driving is two runs, both on 4 Jul.

Pair rows per type (÷ 36,000 gives follower-hours):

**Option 1, by run** (`by_run.toml`). Test: platoon10 (human), platoon9 (ACC-min, 4 Jul), 050719_platoon1 (ACC-min, 5 Jul). Val: platoon8. Train: the rest. ACC-max cannot be tested.

| Type | train | val | test |
| --- | --- | --- | --- |
| human | 56606 | 0 | 49478 |
| ACC-min | 220060 | 37148 | 114549 |
| ACC-max | 49140 | 0 | 0 |

**Option 2, by day** (`by_day.toml`). Train on 4 Jul, test on 5 Jul. This tests ACC-min only, and only for a new day and vehicle order (A8, Mercedes, BMW, Tesla, A6, which never occurs on 4 Jul).

| Type | train | test |
| --- | --- | --- |
| human | 106084 | 0 |
| ACC-min | 203927 | 167830 |
| ACC-max | 49140 | 0 |

**Option 3, leave one follower vehicle out** (`lovo.toml`, four folds). Every type is tested. The held-out vehicle's leader and follower are in train at the same times, so a platoon-wide perturbation is seen in train through the neighbouring pairs. BMW(X5) is always at position 3.

| Held-out vehicle | human train / test | ACC-min train / test | ACC-max train / test |
| --- | --- | --- | --- |
| Audi(A6) | 78293 / 27791 | 280264 / 91493 | 36847 / 12293 |
| BMW(X5) | 77901 / 28183 | 277621 / 94136 | 36847 / 12293 |
| Mercedes(AClass) | 78378 / 27706 | 279544 / 92213 | 36851 / 12289 |
| Tesla(Model3) | 83680 / 22404 | 277842 / 93915 | 36875 / 12265 |

**Option 4, by run plus time blocks** (`by_run_time_blocks.toml`). Option 1, plus platoon4 split in time: its last 30% goes to test. Train chunks must end at least 60 s before the cut and test chunks start at or after it; chunks in between are excluded. **This is a weaker test than a held-out run**: same run, day, vehicle order and calibration, adjacent in time. The manual runs stay held out whole (platoon10 is in test). The config takes a list, so platoon3 can be block-split too if needed.

| Type | train | val | test | excluded (buffer) |
| --- | --- | --- | --- | --- |
| human | 56606 | 0 | 49478 | 0 |
| ACC-min | 220060 | 37148 | 114549 | 0 |
| ACC-max | 31015 | 0 | 13325 | 4800 |

## 7. Time per controller type vs openACC Table 4

| | Table 4 (h) | In these files (h) |
| --- | --- | --- |
| Human | 3.12 | 3.13 follower-h (2 runs × 4 followers) |
| ACC | 15.59 | 11.86 ACC-follower-h; **15.60** counting the leader too (ACC in all 10 runs, 3.75 h) |

The files appear to hold all of Table 4's AstaZero time. Table 4's ACC figure appears to count every ACC-driven vehicle, including the leader in the manual runs. The pair table keeps 2.95 h human, 10.33 h ACC-min and 1.37 h ACC-max follower time.

## 8. Speed statistics (`phantomjam.stats`, `Results/stats/stats.json`)

### 8.1 Speed SD (follower speed v over the pair table)

| | Rows | Mean v (m/s) | Speed SD (m/s) | Within-chunk SD (m/s) | 3 / 5 / 7 / 10% of SD (m/s) | 3 / 5 / 7 / 10% of within-chunk SD |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 526981 | 18.31 | **4.80** | 3.59 | 0.144 / 0.240 / 0.336 / 0.480 | 0.108 / 0.179 / 0.251 / 0.359 |
| human | 106084 | 18.30 | 4.44 | 2.94 | 0.133 / 0.222 / 0.311 / 0.444 | 0.088 / 0.147 / 0.206 / 0.294 |
| ACC-min | 371757 | 18.27 | 4.97 | 3.81 | 0.149 / 0.249 / 0.348 / 0.497 | 0.114 / 0.191 / 0.267 / 0.381 |
| ACC-max | 49140 | 18.66 | 4.18 | 3.06 | 0.126 / 0.209 / 0.293 / 0.418 | 0.092 / 0.153 / 0.214 / 0.306 |

"Within-chunk SD" is the RMS deviation from each chunk's mean speed. It leaves out speed changes between chunks (lap-to-lap set-speed changes, stops). Which SD the noise levels refer to is a choice for the team. The C2 checks used the SD of a stationary simulated series, which is closer to within-chunk.

### 8.2 Gap band per speed bin, and near-equilibrium share

**Proposed bin width: 2 m/s.**
- It matches the proposed event depth (a dip of at least 2 m/s), so a dip moves a sample by about one bin.
- Driving is concentrated in 12–30 m/s, where every type has at least 1,000 rows per 2 m/s bin in almost every bin.
- The ACC-min median gap changes by only about 1–2 m per bin while the 5–95% band is 8–27 m wide, so finer bins would add noise rather than resolution.
- With 1 m/s bins, every human and ACC-max bin between 2 and 14 m/s would be sparse.

Bins 2–12 m/s hold only acceleration from standstill and braking to it, and are sparse for human and ACC-max ("sparse" means fewer than 600 rows, i.e. 60 s of follower time).

**Proposed near-equilibrium definition:** |Δv| < 0.5 m/s and |a| < 0.2 m/s², held for at least 5 s in a row within one chunk. Overall share: 0.39 (human 0.27, ACC-min 0.40, ACC-max 0.57). The 0–2 m/s bin is mostly **standstill**, which meets the definition trivially. If near-equilibrium is meant to mean steady following, a minimum speed should be added (proposal: v ≥ 2 m/s).

| Speed bin (m/s) | All: n | All: 5–95% gap (m) | Human | ACC-min | ACC-max | Near-eq share (all / human / min / max) |
| --- | --- | --- | --- | --- | --- | --- |
| 0-2 | 7097 | 1.8–6.4 | 1.6–8.8 (n 777) | 1.8–6.0 (n 6004) | 3.3–8.6 (n 316, sparse) | 0.61 / 0.46 / 0.64 / 0.42 |
| 2-4 | 1276 | 4.7–16.4 | 3.8–22.2 (n 148, sparse) | 4.7–16.0 (n 1011) | 5.7–15.1 (n 117, sparse) | 0.00 / 0.00 / 0.00 / 0.00 |
| 4-6 | 1328 | 6.9–22.3 | 7.6–28.6 (n 202, sparse) | 6.8–17.5 (n 1040) | 10.3–19.2 (n 86, sparse) | 0.00 / 0.00 / 0.00 / 0.00 |
| 6-8 | 1923 | 8.0–27.6 | 10.6–35.2 (n 214, sparse) | 7.8–21.2 (n 1632) | 13.5–23.9 (n 77, sparse) | 0.00 / 0.00 / 0.00 / 0.00 |
| 8-10 | 3680 | 9.0–26.7 | 12.9–42.3 (n 187, sparse) | 8.9–21.5 (n 3442) | 16.5–27.5 (n 51, sparse) | 0.00 / 0.00 / 0.00 / 0.00 |
| 10-12 | 7408 | 10.2–24.9 | 14.1–42.9 (n 300, sparse) | 10.2–23.0 (n 7040) | 19.4–33.0 (n 68, sparse) | 0.00 / 0.00 / 0.00 / 0.00 |
| 12-14 | 57437 | 14.3–25.4 | 15.6–29.8 (n 10957) | 13.9–21.8 (n 46363) | 23.6–43.9 (n 117, sparse) | 0.54 / 0.41 / 0.58 / 0.00 |
| 14-16 | 53539 | 14.7–52.8 | 18.3–54.6 (n 17536) | 13.8–25.3 (n 30269) | 34.8–57.8 (n 5734) | 0.26 / 0.25 / 0.21 / 0.53 |
| 16-18 | 112642 | 17.2–58.6 | 23.1–62.9 (n 33175) | 16.0–26.7 (n 53017) | 37.3–59.4 (n 26450) | 0.47 / 0.38 / 0.37 / 0.79 |
| 18-20 | 150524 | 18.5–36.3 | 24.0–61.8 (n 12484) | 18.4–26.3 (n 137035) | 36.5–73.9 (n 1005) | 0.55 / 0.26 / 0.58 / 0.00 |
| 20-22 | 36985 | 19.3–57.9 | 26.6–80.4 (n 5860) | 18.9–33.6 (n 29962) | 41.4–80.2 (n 1163) | 0.07 / 0.03 / 0.09 / 0.00 |
| 22-24 | 23325 | 20.1–85.7 | 31.8–89.7 (n 9865) | 18.4–44.9 (n 8782) | 50.0–86.6 (n 4678) | 0.09 / 0.12 / 0.01 / 0.17 |
| 24-26 | 30551 | 21.0–86.1 | 35.1–89.6 (n 6864) | 20.3–41.3 (n 16092) | 48.5–88.9 (n 7595) | 0.29 / 0.25 / 0.25 / 0.43 |
| 26-28 | 24462 | 22.8–80.8 | 33.3–91.3 (n 6097) | 22.1–41.3 (n 16682) | 57.9–93.2 (n 1683) | 0.21 / 0.07 / 0.29 / 0.00 |
| 28-30 | 9791 | 24.8–73.9 | 36.5–98.3 (n 1418) | 24.5–46.5 (n 8373) | – | 0.04 / 0.00 / 0.05 / – |
| 30-32 | 2962 | 28.5–55.4 | – | 28.5–55.4 (n 2962) | – | 0.00 / – / 0.00 / – |
| 32-34 | 1820 | 33.7–64.1 | – | 33.7–64.1 (n 1820) | – | 0.00 / – / 0.00 / – |
| 34-36 | 231 | 39.4–53.3 | – | 39.4–53.3 (n 231, sparse) | – | 0.00 / – / 0.00 / – |

Speeds above 30 m/s occur only in ACC-min runs on 4 Jul (platoon5–9), at positions 3–5. The leader never goes above 27.7 m/s.
