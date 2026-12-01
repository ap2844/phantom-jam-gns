# Data audit: UGA EV platoon (OPD/TPD), GA-72

Audit of the raw files only, 24 Nov 2026, before amendment 3. No event, dip, D or label was computed. Leader-only slowdown counts (platoon-leader speed alone) are given as allowed. Items marked **unconfirmed** could not be checked against a primary source.

## 1. Source and licence

- Repository: github.com/UGA-MOBILITY-LAB/ev-car-following-opd. It holds only `README.md`, `LICENSE` and two images. The data are in a public Google Drive folder linked from the README (`drive.google.com/drive/folders/18L-EAKB0W2g7jJbiFH8zRxq0K0Toa28y`), downloaded with `python -m phantomjam.download_external --dataset uga_ev` (gdown).
- Paper: Zhu, Yao, Zhao and Li, "Investigating the car-following behavior of electric vehicles with one-pedal driving", *Communications in Transportation Research* 6(2), 9640030, June 2026, DOI 10.26599/COMMTR.2026.9640030. Only the landing page could be read (sciopen.com). The full text (PDF) was not reachable.
- Licence text as it appears:
  - Repository `LICENSE`: "MIT License / Copyright (c) 2025 Nathan Zhu / Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software") ..."
  - Paper landing page: "This is an open access article under the terms of the Creative Commons Attribution 4.0 International License (CC BY 4.0 http://creativecommons.org/licenses/by/4.0/)."
  - The Drive folder has no licence file. **Unconfirmed:** which licence covers the data. The MIT text names "software and associated documentation files". The CC BY 4.0 text covers the article. Our use (non-commercial course project, data not redistributed) is compatible with both.

## 2. Files

48 CSV files, 17.4 MB (`Data/raw/uga_ev/MANIFEST.json` has sizes and SHA-256): `rawData/LEADCAR/leadingcar{1..12}.csv` (4.6 MB) and `rawData/FLWCAR{1,2,3}/followingcar_{i}_{1..12}.csv` (4.6, 4.6 and 4.5 MB). One file per car and experiment. All were recorded on 28 Feb 2025 (UTC time stamps).

Columns (every file): `Record, Time` (ISO UTC, 0.1 s), `Latitude, Longitude, Altitude, Speed, GForceX, GForceY, GForceZ, Lap`.

## 3. Sampling, units and alignment

- **Sampling rate in the files: 10 Hz.** Every consecutive time step in all 48 files is exactly 0.1 s, with no break.
- **Speed is km/h**, although the README does not say so. The median ratio of `Speed` to the speed from successive positions is 3.606 in every file checked (3.6 = km/h). Converted to m/s.
- The four cars of an experiment start and stop logging at different times, by up to 40 s. They are aligned on their UTC time stamps to one 0.1 s grid. A car is missing outside its own log.

## 4. Vehicle order, controller type and headway

- README: lead 2021 Lexus UX 200 (ICE, ACC-equipped), then 2024 Ford Mustang Mach-E, 2023 Kia Niro EV, 2023 Kia Niro EV. **Order checked from positions:** in all 12 experiments the projection of the car-to-car vector on the leader's heading is positive for LEADCAR → FLWCAR1 → FLWCAR2 → FLWCAR3 (0.0% negative), except FLWCAR3 in experiment 12 (28% negative) and its 1.9 to 155 m spread in experiment 11, which are the vehicle the authors exclude.
- Controller type per experiment (README table, the same for all three followers):

| Exp. | Pedal | Control | Headway | Lead adaptation | Type used |
| --- | --- | --- | --- | --- | --- |
| 1, 2 | OPD | ACC | Longest | Low, High | ACC-max |
| 3, 4 | TPD | ACC | Longest | Low, High | ACC-max |
| 5 | OPD | ACC | Shortest | Low | excluded |
| 6 | OPD | ACC | Shortest | High | ACC-min |
| 7 | TPD | ACC | Shortest | Low | excluded |
| 8 | TPD | ACC | Shortest | High | ACC-min |
| 9, 10 | OPD | Manual | – | Low, High | human |
| 11, 12 | TPD | Manual | – | Low, High | human |

- "Longest" and "Shortest" are each car's own longest and shortest ACC settings. **Unconfirmed:** the number of settings and their time gaps per vehicle (the paper text was not reached).
- Pedal mode (OPD/TPD) and lead adaptation rate are kept as file metadata. They are not controller types.

## 5. Gap

There is no gap column. **The gap is computed from GPS positions.** Positions go to a local metric frame (equirectangular, around each run's mean position). The gap is the distance between the leader's and the follower's antennas, signed by the projection on the leader's heading (from its positions ±1 s), minus the leader's length. Both antennas are windshield-mounted "at a consistent mounting position" (README), so the remaining offset is the difference in antenna distance from each car's front. That offset is constant and does not affect gap rates or D. Lengths used: Lexus UX 200 4.495 m, Mustang Mach-E 4.713 m, Niro EV 4.420 m. **Unconfirmed:** these are manufacturer figures from memory, not checked against a source.

The README states "~10 cm positional accuracy" and "velocity noise ~0.1–0.3 m/s" for the RaceBox units.

## 6. Authors' exclusions

Applied as given in the task brief: experiments 5 and 7 are not converted, and the fourth vehicle (FLWCAR3) is dropped in experiments 11 and 12. **Unconfirmed against the paper** (not reached). The data support the vehicle exclusion: see section 4. Nothing in the raw files of experiments 5 and 7 was examined to explain their exclusion.

## 7. Measured speed noise

Method (`phantomjam.noise_audit`, fixed before any floor was computed): steady stretches of every car are 20 s pieces with speed within a 1 m/s range and above 5 m/s, with no missing sample. σ_diff is 1.4826 × the MAD of the second differences divided by √6. σ_resid is the SD of the residual from a centred 5 s moving average. The dataset's noise is the larger of the two medians. The same method on AstaZero gives 0.0249 m/s, against the 0.02 m/s assumed in c6 and c8.

| Steady pieces | σ_diff median | σ_resid median | **Noise used** |
| --- | --- | --- | --- |
| 214 | 0.028 m/s | 0.038 m/s | **0.038 m/s** |

This is below the README's 0.1 to 0.3 m/s. **Unconfirmed** why: the receiver may filter its speed output. The high-frequency share of speed-increment power is 0.63 (audit), so the series is not smoothed in the way the openACC campaigns are.

## 8. Quality rules (AstaZero rules; amendment 1, A2, per pair)

| Rule | Result |
| --- | --- |
| Gap column or computable gap | computable from GPS positions (section 5) |
| Per-car speed | yes, all four cars |
| At least one follower | 3 direct pairs (2 in experiments 11 and 12) |
| Per-pair r ≥ 0.99, gap rate against Δv (raw converted file, SG 11 samples, follower speed > 1 m/s) | 19 of 28 pairs pass; no file has a pair at r < 0 |
| Pooled r (registered campaign rule, information only) | 0.945 |

| Run | Direct pairs | r per pair | A2 | Leader slowdowns, rule v2 (recovering / held / no hold / truncated) | Pair-table rows kept (A10 tolerance) |
| --- | --- | --- | --- | --- | --- |
| exp01 | 3 | p2 0.9940, p3 0.9961, p4 0.9885 | pass 2, 3 | 3 / 1 / 0 / 1 | 12689 of 13240 |
| exp02 | 3 | p2 0.9958, p3 0.6995, p4 0.6069 | pass 2 | 2 / 1 / 0 / 1 | 13143 of 14441 |
| exp03 | 3 | p2 0.9980, p3 0.9934, p4 0.9961 | pass 2, 3, 4 | 2 / 2 / 0 / 1 | 13395 of 13395 |
| exp04 | 3 | p2 0.9959, p3 0.9813, p4 0.9831 | pass 2 | 4 / 1 / 0 / 1 | 13002 of 13128 |
| exp06 | 3 | p2 0.9908, p3 0.9977, p4 0.9939 | pass 2, 3, 4 | 3 / 1 / 0 / 1 | 11812 of 11833 |
| exp08 | 3 | p2 0.9942, p3 0.9872, p4 0.9834 | pass 2 | 3 / 1 / 0 / 1 | 10043 of 11205 |
| exp09 | 3 | p2 0.9755, p3 0.9924, p4 0.9700 | pass 3 | 3 / 1 / 0 / 1 | 13992 of 14192 |
| exp10 | 3 | p2 0.9948, p3 0.9983, p4 0.9922 | pass 2, 3, 4 | 2 / 0 / 1 / 1 | 9934 of 11920 |
| exp11 | 2 | p2 0.9986, p3 0.9988 | pass 2, 3 | 2 / 1 / 0 / 1 | 8576 of 8576 |
| exp12 | 2 | p2 0.9966, p3 0.9986 | pass 2, 3 | 2 / 1 / 0 / 1 | 7571 of 7571 |

Leader-only: 36 slowdowns pass event rule v2 (26 recovering, 10 held), 1 does not hold, and 10 are truncated (the final stop). Platoon-leader depths run from 2.0 to 11.4 m/s.

Pair-table consistency tolerance (amendment 3, A10): the median gap-check RMSE of the passing pairs is 0.089 m/s, against AstaZero's 0.0204. The tolerance is therefore 0.88 m/s. At the AstaZero tolerance of 0.2 m/s, the scattered drops broke the series into fragments under 60 s and only 34% of computable rows were kept. With 0.88 m/s, 96% are kept.

## 9. Floor (c8 at measured noise and rate)

`Checks/c8_dip_floor.py --datasets` at 0.038 m/s and 0.1 s: 1.0 m/s gives 0.949 to 1.054 (outside), 1.5 m/s gives 0.964 to 1.037 (inside). **Floor 1.5 m/s.** All 36 v2 leader slowdowns are at least 1.5 m/s deep. **Kept.**
