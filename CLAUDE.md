# CLAUDE.md

AI3001 course project: a learned car-following model (GNS-style), string-stability prediction and a training-noise audit, on the openACC AstaZero campaign.

## Folder naming rule
- Top-level folders have an initial capital only: `Src`, `Tests`, `Checks`, `Configs`, `Docs`, `Data`, `Results`, `Jobs` (never `DATA`).
- Everything below a top-level folder is lowercase: `Data/raw/astazero`, `Results/stats`, `Src/phantomjam`.
- File names are not affected: Python files and modules are lowercase (imports must work), and root files keep their usual names (`README.md`, `CLAUDE.md`, `HANDOFF.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`).

## Layout
```
Src/phantomjam/   package: load_openacc, splits, stats, evaluate, config
Tests/            pytest, synthetic data only
Checks/           numerical checks C1-C5 (run from inside Checks/)
Configs/          data.toml, stats.toml, eval.toml, splits/*.toml
Docs/             data_audit.md, prereg_draft.md (DRAFT; the committed prereg will be Docs/prereg.md)
Data/             git-ignored: raw/astazero (13 files), processed/<campaign>/pairs.parquet
Results/          stats/ committed; runs/ git-ignored
Jobs/slurm/       cluster job files
```

## Conventions
- Δv = v_leader − v. Δt = 0.1 s. Semi-implicit Euler (update v, then x with the new v).
- Margin m = ½ f_v² − f_Δv f_v − f_s. Sign limits f_s ≥ 0, f_v ≤ 0, f_Δv ≥ 0. No past accelerations in the drift. The margin is never in the loss.
- **No events, labels or depth ratios D on real data before `Docs/prereg.md` is committed.** `Docs/prereg_draft.md` does not count.
- Dataset, split, statistics and baseline choices live in `Configs/`, not in code.
- The repo must run from a plain Python venv (Python >= 3.11). No WSL-only steps.
- Data is never committed. Nothing over 5 MB is committed.
- HPC, if ever used: account `courses`, QoS `course`, partition `rtx`, 1 GPU, 12 h, at most 2 running and 10 submitted, `gpu:1g.24gb` or `gpu:2g.48gb`, never h200. Keep raw data in /home; /scratch is purged.

## Commands
```
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m phantomjam.load_openacc                 # -> Data/processed/astazero/pairs.parquet, Results/stats/drop_report.json
python -m phantomjam.splits                       # per-type row counts for every split config
python -m phantomjam.stats                        # -> Results/stats/stats.json
pytest
```

## Before pushing
Check that no data, venv or file over 5 MB is tracked (works on any OS from the venv):
```
python -c "import subprocess,os; f=subprocess.check_output(['git','ls-files']).decode().split(chr(10)); f=[x for x in f if x]; bad=[x for x in f if x.startswith(('Data/','.venv/')) or x.endswith(('.csv','.parquet')) and not x.startswith('Tests/')]; big=[x for x in f if os.path.getsize(x)>5*2**20]; print(len(f),'tracked; data/venv:',bad or 'none','; over 5 MB:',big or 'none')"
```
