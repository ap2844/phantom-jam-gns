# Data audit: openACC ZalaZONE campaign

Written from a full scan of the raw files (`phantomjam.audit_campaign`, `Results/stats/zalazone/audit.json`) and the pair-table builder (`phantomjam.load_campaign`, `Results/stats/zalazone/drop_report.json`). **No events, dips, depth ratios D or labels have been computed on these data.** The structure follows `Docs/data_audit.md` (AstaZero).

Raw location: `Data/raw/zalazone/` (77 files, 245,536,882 bytes), downloaded on 24 Nov 2026 file by file from the JRC FTP folder `ZalaZone/`.

## 1. Support files

**Zala_notes.txt**
- Four days, 6 to 9.10.2019, at the ZalaZONE proving ground (Hungary), on two tracks: the **Dynamic Platform** (perturbations: "a quick deceleration to a new speed and a subsequent acceleration to restore the desired speed, from an equilibrium speed for the platoon") and the **Handling Course** (the leader on cruise control at constant speed, no perturbations, to study road geometry).
- Low speeds (30–60 km/h). Up to 11 vehicles: a leader and ten commercial ACC cars, in varied orders and settings.
- Equipment: Racelogic VBOX, Ublox 9 and a tracker app. "The data from the different sensors have been fused and interpolated to 10 Hz using 2nd degree B-splines."
- Distance_setting S (short, the vehicle's minimum), M (medium) or L (long, maximum). SL marks handling runs where the platoon used S except two cars on L; the file `Long setting vehs in mixed timegap experiment handling.csv` lists those cars per file.
- A missing vehicle's columns are absent from the file, but it stays in the metadata order.
- Negative IVS occurs in 16 handling files (named in the notes).
- Lat and Lon are in degrees here (about 46.9 and 16.8), not radians as in the other campaigns.

**ZalaZONE_veh_specifications.csv**: Tesla Model X, 3 and S; Mercedes GLE 450; Jaguar I-Pace; BMW i3s; Audi e-tron; Toyota RAV4; Mazda 3; Audi A4 Avant. The leader (SMART_TARGET in the files) is not listed.

**copyright.txt** (identical to AstaZero's): (c) European Union 1995–2026, licensed under **CC BY 4.0** under Commission Decision 2011/833/EU. Reuse is allowed with appropriate credit and with any changes indicated.

## 2. Per-file metadata and structure

| File | Date | Vehicle order (pos 1 → n) | N | ACC | Setting | Min | Direct pairs | Driver values (samples) | Missing cells | IVS < 0 | IVS > 120 | r min / median | Kept % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dynamic_part1.csv | 2019-10-08 | SMART_TARGET → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 | 6 | 1 | S | 9.2 | 2,3,4,5,6 | none | 6 | 0 | 0 | 0.875 / 0.958 | 2.3 |
| dynamic_part2.csv | 2019-10-08 | SMART_TARGET → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 | 6 | 1 | L | 8.6 | 2,3,4,5,6 | none | 0 | 0 | 0 | 0.893 / 0.915 | 0.0 |
| dynamic_part3.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 5.5 | 2,3,4,5,6,7,8,9,10,11 | none | 6 | 0 | 0 | 0.976 / 0.986 | 75.2 |
| dynamic_part4.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 3.7 | 2,3,4,5,6,7,8,9,10,11 | none | 6 | 0 | 0 | 0.798 / 0.982 | 18.7 |
| dynamic_part5.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → BMW_I3 → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 10 | 1 | S | 4.4 | 2,3,4,5,6,7,8,9,10 | none | 214 | 0 | 0 | 0.654 / 0.893 | 6.3 |
| dynamic_part6.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → BMW_I3 → TESLA_MODELX → TESLA_MODELS → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 9 | 1 | S | 2.0 | 2,3,4,5,6,7,8,9 | none | 15 | 0 | 0 | 0.714 / 0.929 | 8.1 |
| dynamic_part7.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_E_TRON → TOYOTA_RAV4 | 6 | 1 | S | 1.6 | 2,3,4,5,6 | none | 183 | 0 | 0 | 0.855 / 0.949 | 18.3 |
| dynamic_part8.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_E_TRON | 5 | 1 | M | 7.4 | 2,3,4,5 | none | 6 | 0 | 0 | 0.766 / 0.914 | 14.3 |
| dynamic_part9.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_E_TRON | 5 | 1 | M | 12.0 | 2,3,4,5 | none | 0 | 0 | 0 | 0.887 / 0.956 | 5.6 |
| dynamic_part10.csv | 2019-10-08 | SMART_TARGET → MERCEDES_GLE450 → TESLA_MODELX → AUDI_E_TRON | 4 | 1 | S | 12.6 | 2,3,4 | none | 0 | 0 | 0 | 0.910 / 0.954 | 3.0 |
| dynamic_part11.csv | 2019-10-08 | SMART_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 8.7 | 2,3,4,5,6,7,8,9,10,11 | none | 54 | 0 | 0 | 0.772 / 0.907 | 31.4 |
| dynamic_part12.csv | 2019-10-08 | SMART_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 2.2 | 2,3,4,5,6,7,8,9,10,11 | none | 151 | 0 | 0 | 0.845 / 0.966 | 6.8 |
| dynamic_part13.csv | 2019-10-08 | SMART_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 7.4 | 2,3,4,5,6,7,8,9,10,11 | none | 0 | 0 | 0 | 0.878 / 0.964 | 21.0 |
| dynamic_part14.csv | 2019-10-08 | SMART_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 10 | 1 | S | 1.7 | 2,3,4,5,6,7,8,9,10 | none | 29 | 0 | 0 | 0.363 / 0.834 | 29.7 |
| dynamic_part15.csv | 2019-10-08 | SMART_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 | 10 | 1 | L | 7.0 | 2,3,4,5,6,7,8,9,10 | none | 4808 | 0 | 0 | 0.709 / 0.925 | 36.9 |
| dynamic_part16.csv | 2019-10-08 | SMART_TARGET → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON | 7 | 1 | L | 2.0 | 2,3,4,5,6,7 | none | 22 | 0 | 0 | 0.749 / 0.983 | 33.2 |
| dynamic_part17.csv | 2019-10-08 | SMART_TARGET → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → BMW_I3 → AUDI_E_TRON | 6 | 1 | S | 11.5 | 2,3,4,5,6 | none | 0 | 0 | 0 | 0.894 / 0.980 | 15.8 |
| dynamic_part18.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS | 10 | 1 | L | 4.2 | 2,3,4,5,6,7,8,9,10 | none | 6 | 0 | 0 | 0.755 / 0.978 | 47.0 |
| dynamic_part19.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | L | 2.4 | 2,3,4,5,6,7,8,9,10,11 | none | 8 | 0 | 0 | 0.915 / 0.988 | 61.9 |
| dynamic_part20.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 2.5 | 2,3,4,5,6,7,8,9,10 | none | 2 | 0 | 0 | 0.209 / 0.955 | 46.3 |
| dynamic_part21.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 2.1 | 2,3,4,5,6,7,8,9,10 | none | 11 | 0 | 0 | 0.653 / 0.931 | 7.2 |
| dynamic_part22.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELS → AUDI_A4 | 9 | 1 | S | 0.5 | 2,3,4,5,6,7,8,9 | none | 10 | 0 | 0 | 0.887 / 0.974 | 0.0 |
| dynamic_part23.csv | 2019-10-08 | SMART_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELS | 8 | 1 | S | 1.2 | 2,3,4,5,6,7,8 | none | 3 | 0 | 0 | 0.913 / 0.986 | 0.0 |
| dynamic_part24.csv | 2019-10-08 | SMART_TARGET → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MAZDA_3 → AUDI_A4 | 10 | 1 | L | 8.9 | 2,3,4,5,6,7,8,9,10 | none | 18 | 0 | 0 | 0.948 / 0.977 | 48.4 |
| dynamic_part25.csv | 2019-10-08 | SMART_TARGET → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MAZDA_3 → AUDI_A4 | 9 | 1 | L | 2.3 | 2,3,4,5,6,7,8,9 | none | 11 | 0 | 0 | 0.984 / 0.994 | 65.4 |
| dynamic_part26.csv | 2019-10-08 | SMART_TARGET → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MAZDA_3 → AUDI_A4 | 9 | 1 | S | 1.2 | 2,6,7 | none | 92 | 0 | 0 | 0.576 / 0.990 | 0.0 |
| handling_part1.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 4.7 | 3,4,5,6,7,8,9,10 | none | 11657 | 0 | 0 | 0.962 / 0.991 | 31.7 |
| handling_part2.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | S | 5.3 | 3,4,5,6,7,8,9,10,11 | none | 1808 | 0 | 0 | 0.953 / 0.993 | 34.0 |
| handling_part3.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | S | 8.6 | 3,4,5,6,7,8,9,10,11 | none | 9495 | 0 | 0 | 0.809 / 0.978 | 33.7 |
| handling_part4.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | S | 8.9 | 5,6,7,8,9,10,11 | none | 157 | 0 | 0 | 0.789 / 0.984 | 12.4 |
| handling_part5.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | SL | 5.0 | 5,6,7,8,9,10,11 | none | 136 | 0 | 0 | 0.919 / 0.978 | 3.4 |
| handling_part6.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | SL | 8.7 | 5,6,7,8,9,10,11 | none | 150 | 0 | 0 | 0.887 / 0.982 | 10.6 |
| handling_part7.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | SL | 8.7 | 5,6,7,8,9,10,11 | none | 742 | 0 | 0 | 0.858 / 0.958 | 5.3 |
| handling_part8.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | L | 8.7 | 3,4,5,6,7,8,9,10,11 | none | 220 | 0 | 0 | 0.976 / 0.993 | 57.8 |
| handling_part9.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 9 | 1 | L | 5.5 | 5,6,7,8,9 | none | 100 | 316 | 0 | 0.954 / 0.972 | 0.0 |
| handling_part10.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 9 | 1 | L | 4.2 | 5,6,7,8,9 | none | 61 | 0 | 1268 | 0.843 / 0.937 | 0.0 |
| handling_part11.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 4.7 | 5,6,7,8,9,10 | none | 173 | 0 | 44 | 0.903 / 0.980 | 0.0 |
| handling_part12.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | SL | 4.7 | 5,6,7,8,9,10 | none | 44 | 256 | 603 | 0.876 / 0.946 | 0.0 |
| handling_part13.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | L | 8.7 | 3,4,5,6,7,8,9,10,11 | none | 12 | 0 | 0 | 0.981 / 0.992 | 65.7 |
| handling_part14.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → AUDI_A4 | 11 | 1 | S | 1.3 | 3,4,5,6,7,8,9,10,11 | none | 4 | 235 | 0 | 0.984 / 0.996 | 0.0 |
| handling_part15.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 5.4 | 3,4,5,6,7,8,9,10 | none | 12 | 0 | 0 | 0.957 / 0.988 | 33.4 |
| handling_part16.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | S | 6.3 | 3,4,5,6,7,8,9,10 | none | 105 | 278 | 0 | 0.852 / 0.988 | 18.8 |
| handling_part17.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | SL | 5.5 | 3,4,5,6,7,8,9,10 | none | 8969 | 203 | 0 | 0.172 / 0.964 | 0.0 |
| handling_part18.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → JAGUAR_I_PACE → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 10 | 1 | SL | 5.3 | 5,6,7,8,9,10 | none | 108 | 0 | 0 | 0.897 / 0.967 | 0.0 |
| handling_part19.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 9 | 1 | SL | 6.6 | 5,6,7,8,9 | none | 236 | 0 | 0 | 0.889 / 0.986 | 0.0 |
| handling_part20.csv | 2019-10-09 | SKODA_TARGET → MAZDA_3 → TOYOTA_RAV4 → AUDI_E_TRON → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → AUDI_A4 | 9 | 1 | L | 5.1 | 5,6,7,8,9 | none | 865 | 164 | 44 | 0.788 / 0.959 | 0.0 |
| handling_part21.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 8.3 | 2,3,4,5,6,7,8,9,10,11 | none | 7488 | 137 | 0 | 0.563 / 0.994 | 56.7 |
| handling_part22.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 5.3 | 3,4,5,6,7,8,11 | none | 1342 | 7 | 0 | 0.837 / 0.980 | 3.1 |
| handling_part23.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 4.5 | 3,4,5,6,7,8,11 | none | 122 | 0 | 0 | 0.807 / 0.984 | 0.0 |
| handling_part24.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | SL | 4.6 | 3,4,5,6,7,8,11 | none | 2536 | 0 | 0 | 0.819 / 0.986 | 0.0 |
| handling_part25.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 4.6 | 3,4,5,6,7,8,11 | none | 42 | 0 | 68 | 0.923 / 0.973 | 0.0 |
| handling_part26.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 4.6 | 3,4,5,6,7,8,11 | none | 442 | 24 | 0 | 0.776 / 0.951 | 0.0 |
| handling_part27.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 8.2 | 2,3,4,5,6,7,8 | none | 7884 | 0 | 0 | 0.566 / 0.953 | 14.3 |
| handling_part28.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | SL | 8.4 | 3,4,5,6,7,8 | none | 114 | 0 | 0 | 0.719 / 0.960 | 13.8 |
| handling_part29.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 8.4 | 3,4,5,6,7,8 | none | 482 | 0 | 0 | 0.488 / 0.894 | 10.2 |
| handling_part30.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 8.4 | 3,4,5,6,7,8 | none | 205 | 0 | 0 | 0.652 / 0.950 | 2.4 |
| handling_part31.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 5.3 | 3,4,5,6,7,8 | none | 452 | 7 | 0 | 0.857 / 0.974 | 0.0 |
| handling_part32.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | SL | 8.5 | 3,4,5,6,7,8,9,10,11 | none | 14 | 0 | 0 | 0.989 / 0.993 | 64.6 |
| handling_part33.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | SL | 5.3 | 3,4,5,6,7,8 | none | 935 | 0 | 0 | 0.706 / 0.983 | 0.0 |
| handling_part34.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 5.3 | 3,4,5,6,7,8 | none | 1037 | 0 | 0 | 0.925 / 0.984 | 0.0 |
| handling_part35.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 5.4 | 3,4,5,6,7,8 | none | 901 | 181 | 0 | 0.713 / 0.975 | 0.0 |
| handling_part36.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 4.6 | 3,4,5,6,7,8 | none | 514 | 0 | 267 | 0.849 / 0.939 | 0.0 |
| handling_part37.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | SL | 4.6 | 3,4,5,6,7,8 | none | 764 | 0 | 0 | 0.899 / 0.970 | 0.0 |
| handling_part38.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 3.5 | 3,4,5,6 | none | 7 | 0 | 266 | 0.929 / 0.947 | 0.0 |
| handling_part39.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 10 | 1 | L | 2.8 | 3,4,5,6 | none | 14 | 13 | 0 | 0.906 / 0.940 | 0.0 |
| handling_part40.csv | 2019-10-09 | SKODA_TARGET → JAGUAR_I_PACE → BMW_I3 → MERCEDES_GLE450 → TESLA_MODELX → TESLA_MODELS → TESLA_MODEL3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 4.6 | 3,4,5,6 | none | 328 | 237 | 0 | 0.732 / 0.907 | 0.0 |
| handling_part41.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 4.7 | 3,4,5,6,7,8,9,10,11 | none | 10 | 0 | 0 | 0.988 / 0.997 | 73.2 |
| handling_part42.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 8.4 | 3,4,5,6,7,8,9,10,11 | none | 29 | 0 | 0 | 0.943 / 0.995 | 56.1 |
| handling_part43.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 0 | – | 8.5 | 2,3,4,5,6,7,8,9,10,11 | none | 10184 | 353 | 0 | 0.179 / 0.955 | 21.5 |
| handling_part44.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | S | 3.7 | 2,3,4,5,6,7,8,11 | none | 3789 | 60 | 0 | 0.064 / 0.958 | 4.2 |
| handling_part45.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 10 | 1 | S | 1.5 | 2,3,4,5,6,7,10 | none | 2502 | 0 | 0 | -0.739 / 0.944 | 0.0 |
| handling_part46.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 10 | 1 | SL | 5.2 | 3,4,5,6,7,10 | none | 100 | 0 | 0 | 0.843 / 0.966 | 5.4 |
| handling_part47.csv | 2019-10-09 | SKODA_TARGET → TESLA_MODELX → TESLA_MODEL3 → TESLA_MODELS → MERCEDES_GLE450 → JAGUAR_I_PACE → BMW_I3 → AUDI_E_TRON → TOYOTA_RAV4 → MAZDA_3 → AUDI_A4 | 11 | 1 | L | 5.4 | 3,4,5,6,7,8,11 | none | 69 | 11 | 0 | 0.955 / 0.987 | 10.3 |

"Direct pairs" lists follower positions p for which Speed(p−1), Speed(p) and IVS(p−1) all exist. "Missing cells" counts blank speed and IVS values. "r" is the correlation of the Savitzky–Golay gap rate with the speed difference per pair (section 4). "Kept %" is the share of pair rows in the pair table.

- 73 data files: 26 dynamic, 47 handling. Settings: S in 30 files, L in 22, SL in 13, M in 2; six handling files are manual (ACC = 0, no setting).
- Platoon size varies with the file: 3 to 10 direct pairs (15 files have 9, 8 have 10).
- **42 files have no Speed1** (the leader's columns are absent), mostly handling runs, so their first direct pair starts behind car 2 or later. Several files also lack a car in the middle (for example dynamic_part26 has cars 1, 2, 5, 6, 7), which breaks the chain into pieces.
- There are no Driver columns. Controller type comes from the ACC flag and the file's setting, per car for SL files.

## 3. Time base, missing values, Driver columns

- Every file steps 0.1 s with no breaks.
- **83,021 missing speed or IVS cells**, concentrated in some handling files (for example handling_part1, 3, 17 and 43).

## 4. Value ranges and gap versus speed-difference consistency

- Speed −0.07 to 27.5 m/s; the leader at most 13.3 m/s. A few slightly negative speeds occur near standstill.
- IVS −3.64 to 230 m: 2,482 negative samples and 2,560 over 120 m.

**Gap check.** For each pair, the 11-sample Savitzky–Golay derivative of IVS(p−1) was compared with Speed(p−1) − Speed(p) on samples where the follower is above 1 m/s, the same check as for AstaZero. Pooled over every pair of the campaign: r = **0.9403**; median over pairs 0.9762; lowest pair -0.739; share of samples with |ṡ − Δv| > 0.2 m/s 23.0%. For comparison, AstaZero: pooled r 0.9998, every pair ≥ 0.999, 0.0% of samples over 0.2 m/s.

**The gap signal is noticeably less consistent with the speeds than AstaZero's.** Only 26% of the 520 pairs reach 0.99; the median is 0.976 and the lowest 0.172 (handling_part17). Shifting the gap rate against the speed difference by up to ±1 s raises the pooled r to at most 0.948 (at −0.2 s), so a time offset between sensors does not explain it. 23% of samples are more than 0.2 m/s off. Under any of these readings the campaign is below 0.99.

## 5. Sampling, interpolation and smoothing

Fused from several sensors and interpolated to 10 Hz with second-degree B-splines (notes). The speed increments carry almost no power above 2 Hz (median share 0.0001), the smoothest of all campaigns.

**Smoothing check (data).** Share of the power of the speed increments (Welch spectrum of the first difference of speed) above 2 Hz, per car and file: median 0.0001. AstaZero: 0.0049. Spline interpolation from 3 to 5 Hz leaves almost no power above about 2 Hz; unfiltered 10 Hz GNSS Doppler speed leaves a lot (white measurement noise). The check cannot separate interpolation from low-pass filtering: AstaZero, downsampled from more than 100 Hz, is as quiet above 2 Hz as the spline-interpolated campaigns. It is reported as a description, not as a rule.

## 6. Pair table and drops

Rules (`Configs/data.toml`, the AstaZero rules, unchanged): gap in [0.5, 120] m; |ṡ − Δv| ≤ 0.2 m/s with ṡ from the 11-sample Savitzky–Golay filter (order 2); contiguous kept segments of at least 60 s; 60 s chunks with the tail merged. One rule is added for these files and applied first: a sample with a missing speed or gap is dropped, and any time step other than 0.1 s breaks the series (`phantomjam.load_campaign`). Acceleration and ṡ are filtered within unbroken stretches only; x_lead is integrated from the start of each stretch.

| Rule | Rows dropped | Share of pair rows |
| --- | --- | --- |
| Missing speed or gap (or too short to filter) | 48,912 | 2.8% |
| Gap outside [0.5, 120] m | 8,590 | 0.5% |
| ṡ–Δv mismatch over 0.2 m/s (SG ṡ) | 366,767 | 21.4% |
| Segment shorter than 60 s (26559 fragments) | 900,352 | 52.4% |
| Chunk tail | 0 | 0.0% |
| **Kept** | **392,349** of 1,716,970 | **22.9%** |

Each sample is counted once, against the first rule that drops it. Per-file counts are in the table of section 2 and per follower in `Results/stats/zalazone/drop_report.json`.

22.9% of pair rows survive (10.9 follower-hours). The consistency rule drops 21% outright; fragments do the rest. Dynamic-platform files fare better than handling files: 22 of the 26 dynamic files keep some rows, against 24 of the 47 handling files.

## 7. Hours per controller type

Controller type per sample: the follower's Driver column where it exists (Human → human; ACC → ACC with the file's distance setting); otherwise the file's ACC flag (1 → ACC, 0 → human, 2 or blank → unknown). Settings map to min (shortest), max (longest) and mid (in between) as listed in `Configs/campaigns.toml`.

| Controller type | Raw follower-h (pair columns present) | Pair-table follower-h |
| --- | --- | --- |
| ACC-max | 17.91 | 6.21 |
| ACC-mid | 1.30 | 0.12 |
| ACC-min | 23.10 | 4.23 |
| human | 4.04 | 0.34 |
| **Total** | **46.34** | **10.90** |

## 8. Data-quality exclusion rules (`Docs/prereg.md`)

| Rule | This campaign | Result |
| --- | --- | --- |
| Gap column present | yes | pass |
| Speed for every car | yes | pass |
| At least three followers | at most 10 in any file | pass |
| Gap-rate vs speed-difference r ≥ 0.99 (pooled) | 0.9403 | **fail** |

**Verdict: excluded.** Large platoons and the perturbation design closest to Makridis's, but the gap signal is below the consistency threshold (pooled r 0.940). This is the campaign whose loss matters most: it held the long-setting ACC data (17.9 raw ACC-max follower-hours) that the rationale hoped would allow a held-out ACC-max run.
