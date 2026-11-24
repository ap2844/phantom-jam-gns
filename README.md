# phantom-jam-gns

AI3001 Deep Learning course project. We train a learned car-following model on the openACC AstaZero platoon data and use it to predict whether a speed perturbation grows or dies along a platoon (string stability). We also audit how training noise of the kind used in graph network simulators (GNS) changes that prediction.

## Setup

Python 3.11 or newer (the code uses `tomllib`). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # makes the phantomjam package importable
```

If you use a cluster, check its Python version before setting up (`python3 --version`) and load a module that provides 3.11+ if needed.

## Data

The data are the openACC AstaZero files from the JRC open data portal:
https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/TransportExpData/JRCDBT0001/LATEST/AstaZero/

Download only the files in that AstaZero folder, one by one or with your browser. **Do not point `wget -r` (or any mirroring tool) at the FTP root.** Put them here:

```
Data/raw/astazero/
  ASta_040719_platoon3.csv ... ASta_040719_platoon10.csv   (8 files)
  ASta_050719_platoon1.csv, ASta_050719_platoon2.csv
  AstaZero_notes.txt, AstaZero_veh_specifications.csv, copyright.txt
```

`Data/` is git-ignored. The data are (c) European Union and licensed under CC BY 4.0. Credit the source and say that the data were filtered and restructured (see `Docs/data_audit.md`).

## Running

```bash
python -m phantomjam.download --campaign astazero   # raw files from the JRC FTP (or --all for all seven campaigns)
python -m phantomjam.load_openacc   # builds Data/processed/astazero/pairs.parquet and Results/stats/drop_report.json
python -m phantomjam.load_campaign --all   # pair tables for the other campaigns
python -m phantomjam.audit_campaign --all  # raw-file audits and the data-quality exclusion rules
python -m phantomjam.splits         # prints per-controller-type row counts for every split in Configs/splits/
python -m phantomjam.stats          # writes Results/stats/stats.json
python -m phantomjam.events --campaign astazero         # events, D and labels (Docs/prereg.md)
python -m phantomjam.event_figures --campaign astazero  # six random events plotted
python -m phantomjam.events_v2 --all          # amended analysis (Docs/prereg_amendment_1.md) -> Results/events_v2/
python -m phantomjam.event_figures_v2 --all
python -m phantomjam.events_v3 --all          # amended analysis (2) (Docs/prereg_amendment_2.md) -> Results/events_v3/
python -m phantomjam.event_figures_v3 --all
```

The full rebuild and the pickup check are in `HANDOFF.md`.

All thresholds and choices are in `Configs/*.toml`.

The numerical checks in `Checks/` are run from inside that folder, for example `cd Checks && python c2_sens.py`.

## Tests

```bash
pytest
```

The tests use synthetic data only and do not need the AstaZero files.

## Layout

| Folder | Contents |
| --- | --- |
| `Src/phantomjam/` | download, data loading, audits, splits, statistics, events, evaluation |
| `Tests/` | pytest suite |
| `Checks/` | numerical checks C1–C8 on simulated linear car-following systems |
| `Configs/` | TOML configs for data, campaigns, events, splits, statistics, evaluation, baselines |
| `Docs/` | data audits, pre-registration (`prereg.md`), amendments 1 and 2, and the rationale |
| `Data/` | raw and processed data (not committed) |
| `Results/` | `stats/`, `events/` (registered), `events_v2/` and `events_v3/` (amended) (committed) and `runs/` (not committed) |
| `Jobs/` | cluster job files |
