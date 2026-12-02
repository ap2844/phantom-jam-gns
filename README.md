# phantom-jam-gns

AI3001 Deep Learning course project. We train a learned car-following model on the openACC AstaZero platoon data and use it to predict whether a speed perturbation grows or dies along a platoon (string stability). We also audit how training noise of the kind used in graph network simulators (GNS) changes that prediction.

## Where things are

| Folder | Content |
| --- | --- |
| `Src/phantomjam/` | data pipeline, events and labels, baselines, our model, replay and scoring |
| `Configs/` | all dataset, split, event, statistics and baseline choices |
| `Docs/` | pre-registration and its three amendments (binding, never edited), data audits, deviation notes, equations and diagrams |
| `Results/stats/`, `Results/events*/` | statistics; event tables and summaries: registered, amended, amended (2), amended (3) |
| `Results/models/`, `Results/baselines_12/` | baseline and main-model checkpoints and predictions |
| `Results/baselines_scores/` | Pass 1 scores and per-pair predictions of Baselines 1 to 5 and the main model |
| `Results/submission/` | the results table (`table.md`, `table.csv`, `make_table.py`) and the stored margins (`margins.md`) |
| `Results/chain/` | chain-mode replay (exploratory); plan in `Docs/chain_mode_plan.md` |
| `Results/exploratory/`, `Results/closed_loop/` | exploratory readouts |
| `Extensions/` | **post hoc** models from branch `sota`, commit `18aa560` (see `Extensions/README.md`) |
| `Checks/` | numerical checks on simulated car-following systems |
| `Tests/` | test suite |
| `Jobs/` | cluster and Colab job files |

## Status of results

- The registered Pass 1 verdict (amended analysis (3), v4 labels) is **NOT PASSED**: the main model does not beat registered Baseline 5.
- The registered v4 run took the start level of the predicted dip from the recorded speed, while amendment 3 says the simulated speed. Both results, and why the verdict is the same under both, are in `Docs/deviation_start_level.md`.
- Everything from `Extensions/` is post hoc. The chain-mode replay is exploratory.

## Baseline 5: read this before using the model folders

- `Results/models/baseline5_cf_stability_mlp/` is **misnamed**. It holds **our main monotone model** (early run), not Baseline 5.
- Registered Baseline 5 is `Results/models/baseline5_registered/` (unconstrained MLP, seed 0).
- `Results/models/baseline5_cf_stability_mlp/baseline5_pass1_verdict.json` is old and **superseded**. Do not cite it. The Pass 1 verdict is in `Results/baselines_scores/pass1_v4_verdict.json`.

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

## Running the pipeline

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
python -m phantomjam.events_v4 --all          # amended analysis (3) (Docs/prereg_amendment_3.md) -> Results/events_v4/
python -m phantomjam.event_figures_v4 --all
```

`events_v4 --all` also needs the external datasets of amendment 3; their commands are in `CLAUDE.md`. The full rebuild and the pickup check are in `HANDOFF.md`.

All thresholds and choices are in `Configs/*.toml`.

The numerical checks in `Checks/` are run from inside that folder, for example `cd Checks && python c2_sens.py`.

## Reproducing the results table

Needs `Data/processed/astazero/events_v4.parquet`. It reads stored predictions; nothing is trained or refitted.

```bash
python Results/submission/make_table.py     # -> Results/submission/table.md and table.csv
```

Rows with no stored prediction file are filled from the pair-mode replay of the next section (committed in `Results/chain/`) and are labelled "regenerated by replay".

## Reproducing the chain-mode replay (benchmark 5, exploratory)

Needs `Data/processed/astazero/pairs.parquet` and `events_v4.parquet`. CPU only; no training. The definitions were committed in `Docs/chain_mode_plan.md` before any chain result was computed.

```bash
python -m phantomjam.chain gate      # pair-mode replay must reproduce the stored D_hat
python -m phantomjam.chain run       # -> Results/chain/
python Results/submission/make_table.py
```

## Tests

```bash
pytest
```

Most tests use synthetic data. Some also use the AstaZero files in `Data/` and are skipped without them.
