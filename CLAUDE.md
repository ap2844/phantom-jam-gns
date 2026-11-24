# CLAUDE.md

AI3001 course project: a learned car-following model (GNS-style), string-stability prediction and a training-noise audit, on the openACC AstaZero campaign.

## Folder naming rule
- Top-level folders have an initial capital only: `Src`, `Tests`, `Checks`, `Configs`, `Docs`, `Data`, `Results`, `Jobs` (never `DATA`).
- Everything below a top-level folder is lowercase: `Data/raw/astazero`, `Results/stats`, `Src/phantomjam`.
- File names are not affected: Python files and modules are lowercase (imports must work), and root files keep their usual names (`README.md`, `CLAUDE.md`, `HANDOFF.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`).

## Layout
```
Src/phantomjam/   package: download, load_openacc, load_campaign, audit_campaign, splits, stats, events, event_figures, events_v2, event_figures_v2, events_v3, event_figures_v3, evaluate, config
Tests/            pytest, synthetic data only
Checks/           numerical checks C1-C8 (run from inside Checks/)
Configs/          data.toml, campaigns.toml, events.toml, events_v2.toml, events_v3.toml, stats.toml, eval.toml, baselines.toml, splits/*.toml
Docs/             data_audit*.md, prereg.md (binding), prereg_amendment_1.md (binding for the amended analysis), prereg_amendment_2.md (binding for the amended analysis (2)), prereg_rationale.md, prereg_draft.md (superseded)
Data/             git-ignored: raw/<campaign> (seven campaigns), processed/<campaign>/pairs.parquet, events.parquet
Results/          stats/, events/ (registered), events_v2/ (amended) and events_v3/ (amended (2)) committed; runs/ git-ignored
Jobs/slurm/       cluster job files
```

## Conventions
- Δv = v_leader − v. Δt = 0.1 s. Semi-implicit Euler (update v, then x with the new v).
- Margin m = ½ f_v² − f_Δv f_v − f_s. Sign limits f_s ≥ 0, f_v ≤ 0, f_Δv ≥ 0. No past accelerations in the drift. The margin is never in the loss.
- `Docs/prereg.md` is committed (commit `52e0b57`, the time stamp) and is never edited. Changes are reported deviations (`Results/events/deviations.md`).
- `Docs/prereg_amendment_1.md` (commit `f9df785`) is never edited either. Its results are labelled "amended analysis" everywhere; `Results/events/` is never overwritten by them. Deviations: `Results/events_v2/deviations.md`.
- `Docs/prereg_amendment_2.md` (commit `8c0e52e`) is never edited either. Its results are labelled "amended analysis (2)" ("amended (2)" in the deck); `Results/events/` and `Results/events_v2/` are never overwritten by them, and v1 and v2 must rebuild byte for byte. Pass 1 is judged on the pooled test set only (A7). Deviations: `Results/events_v3/deviations.md`. No further amendment is planned.
- Dataset, split, statistics and baseline choices live in `Configs/`, not in code.
- The repo must run from a plain Python venv (Python >= 3.11). No WSL-only steps.
- Data is never committed. Nothing over 5 MB is committed.
- HPC, if ever used: account `courses`, QoS `course`, partition `rtx`, 1 GPU, 12 h, at most 2 running and 10 submitted, `gpu:1g.24gb` or `gpu:2g.48gb`, never h200. Keep raw data in /home; /scratch is purged.

## Commands
```
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m phantomjam.download --campaign astazero # raw files (--all: all seven campaigns)
python -m phantomjam.load_openacc                 # -> Data/processed/astazero/pairs.parquet, Results/stats/drop_report.json
python -m phantomjam.load_campaign --all          # other campaigns' pair tables
python -m phantomjam.audit_campaign --all         # -> Results/stats/<campaign>/audit.json, exclusion rules
python -m phantomjam.splits                       # per-type row counts for every split config
python -m phantomjam.stats                        # -> Results/stats/stats.json
python -m phantomjam.events --campaign astazero   # -> Data/processed/astazero/events.parquet, Results/events/astazero/
python -m phantomjam.events_v2 --all              # amended analysis -> Data/processed/<campaign>/events_v2.parquet, Results/events_v2/
python -m phantomjam.event_figures_v2 --all       # -> Results/events_v2/<campaign>/figures/
python -m phantomjam.events_v3 --all              # amended analysis (2) -> Data/processed/<campaign>/events_v3.parquet, Results/events_v3/
python -m phantomjam.event_figures_v3 --all       # -> Results/events_v3/<campaign>/figures/
pytest
```

## Before pushing
Check that no data, venv or file over 5 MB is tracked (works on any OS from the venv):
```
python -c "import subprocess,os; f=subprocess.check_output(['git','ls-files']).decode().split(chr(10)); f=[x for x in f if x]; bad=[x for x in f if x.startswith(('Data/','.venv/')) or x.endswith(('.csv','.parquet')) and not x.startswith('Tests/')]; big=[x for x in f if os.path.getsize(x)>5*2**20]; print(len(f),'tracked; data/venv:',bad or 'none','; over 5 MB:',big or 'none')"
```
