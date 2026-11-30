# Colab jobs (Person 2)

`person2_job.py` is the single Colab job for Person 2's remaining runs. You paste one cell into Colab;
the job sets up, checks the data and the frozen events, runs the gates, trains the registered Baseline 5,
scores Pass 1, runs the exploratory analyses, writes a report and commits its own results to
`person2/baselines`. Nothing in it is meant to run on the Windows PC.

**Superseded:** `Jobs/colab/train_baseline5.py` (the old Baseline 5 runner) was deleted in the commit
that added this job. Its work is stage S4 here. It is still in the git history.

Files:

| File | What |
| --- | --- |
| `person2_job.py` | The orchestrator. Runs in the Colab kernel with `%run` (it needs `google.colab` for Drive and the Secret). Standard library only. |
| `person2_stages.py` | The compute stages (S1 to S3 checks, S5 to S7, the report). The job runs each one in a fresh Python process, so the pinned packages installed in S0 are the ones used. |
| `Src/phantomjam/version_replay.py` | D_hat under each label version's own window and depth rules (v1 to v4). |
| `Src/phantomjam/closed_loop.py` | Closed-loop error (exploratory). |
| `Src/phantomjam/exploratory_r45.py` | R4 and R5 (exploratory). |

## One-time setup

1. **Drive folder.** Create `MyDrive/phantomjam/Data/` with the repo's data layout:

   | Path under `MyDrive/phantomjam/Data/` | Needed | Why |
   | --- | --- | --- |
   | `processed/astazero/pairs.parquet` | **yes** | S1 rebuilds the pair table from raw and requires it to equal this file (539,147 rows). |
   | `processed/astazero/events_v4.parquet` | **yes** | The frozen v4 table; S2 requires the rebuilt one to equal it. |
   | `raw/astazero/` (13 files, 100,488,029 bytes) | optional | If missing or incomplete, S1 downloads it from the JRC server and saves a copy back to this folder for later runs. |

   Anything else in `Data/` is copied too and does no harm. Results go to `MyDrive/phantomjam/runs/<run-id>/`.

2. **Colab Secret.** In Colab, open the key icon (Secrets) and add `GITHUB_PUSH_TOKEN`, with "Notebook
   access" switched on. The token needs read and write access to the contents of
   `subhisabharwal/phantom-jam-gns`:
   - if you are a collaborator on that repo (not its owner): a **classic** token with the `repo` scope
     (GitHub's fine-grained tokens cannot reach another user's personal repository);
   - if you own the repo: a fine-grained token for that one repo with "Contents: Read and write" also works.

   The job never prints the token and never writes it to disk or into a remote URL. git gets it through
   `GIT_ASKPASS` from an environment variable of the single git process that needs it (clone, pull, push).

3. **GPU runtime.** Runtime > Change runtime type > a GPU (T4 is enough). Without a GPU the job still
   runs, trains on CPU (much slower) and says so in the report.

## The cells

Smoke run first (about 20 to 30 minutes; writes to Drive only, never commits):

```python
from google.colab import drive, userdata
import urllib.parse, urllib.request
drive.mount('/content/drive')
url = ('https://api.github.com/repos/subhisabharwal/phantom-jam-gns/contents/Jobs/colab/person2_job.py?ref='
       + urllib.parse.quote('person2/baselines', safe=''))
req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + userdata.get('GITHUB_PUSH_TOKEN'),
                                           'Accept': 'application/vnd.github.v3.raw'})
open('/content/person2_job.py', 'wb').write(urllib.request.urlopen(req).read())
%run /content/person2_job.py --smoke
```

Full run: the same cell with the last line changed to

```python
%run /content/person2_job.py
```

Resume a run that failed or was cut off (finished stages are skipped):

```python
%run /content/person2_job.py --resume 20261201T153000Z
```

Other options: `--run-id NAME`, `--drive-root PATH` (default `/content/drive/MyDrive/phantomjam`),
`--branch NAME` (default `person2/baselines`). Keep the Colab tab open during the full run; if the runtime
disconnects, run the cell again with `--resume <run-id>`.

## Stages

| Stage | What | Stops the run if |
| --- | --- | --- |
| S0 setup | Mount Drive, full clone of the branch into `/content/phantom-jam-gns`, git user from the last commit's author, `requirements.txt` pins installed except torch (Colab's CUDA torch is kept), `pip install -e .`; `env.json` (Python, package versions, `torch.version.cuda`, GPU, clone HEAD) | clone or install fails |
| S1 data | Copy `<drive-root>/Data/` into the clone; download raw AstaZero if needed; 13 raw files, 100,488,029 bytes; pair table rebuilt from raw into a temp folder and compared with `pairs.parquet` | any check fails |
| S2 events | `phantomjam.events`, `events_v2`, `events_v3`, `events_v4` with `--campaign astazero`; rebuilt v4 must equal the frozen `events_v4.parquet`; v1 to v3 `Results/events*/astazero/summary.md` must be byte-identical to the committed files and the HANDOFF pickup-check counts must match; every rewritten file under `Results/events*/` is restored with `git checkout` | any mismatch, or a dirty `Results/events*/` after the restore |
| S3 gates | Full pytest suite (104 plus the new tests, 0 failed, 0 skipped); B3 replay on the v4 test set, max abs diff 0 against the committed D_hat; 15 monotone checkpoints, max abs diff < 1e-6 | any gate fails |
| S4 train B5 | Registered Baseline 5, three processes in parallel (human, ACC-min, ACC-max) on the one GPU, `phantomjam.train_baseline5`, settings only from `Configs/baselines.toml`; each type's `.pt`, history `.csv` and `run_record_{type}.json` go to Drive as soon as it finishes | a type fails |
| S5 Pass 1 | v4 (primary): D_hat of registered B5 via `mlp_replay`; table of B1 to B4, registered B5, main model early (5-seed mean, primary per D3) and each seed with `score_v2` and `Configs/eval.toml`; amendment 3 verdict. v1 to v3 (reported alongside): D_hat of every predictor under each version's own rules (`version_replay`), scored with that version's metric. Within-type Spearman v4 (exploratory). | a v4 D_hat is missing |
| S6 closed loop | Exploratory closed-loop error (definition proposed 1 Dec 2026, not agreed) | error |
| S7 R4, R5 | Exploratory R4 and R5 (definitions proposed 1 Dec 2026, not agreed) | error |
| S8 report and commit | `Docs/colab_run_<run-id>.md`, a subsection in section 8 of `Docs/person2_progress.md`; outputs copied into the clone; no `Data/` and nothing over 5 MB staged; commit, `git pull --rebase`, push. If the rebase conflicts or the push is rejected, it pushes to `colab/<run-id>` instead and says so in the Drive copy of the report | staged data or big files |

`--resume` skips every stage with a `stage_<n>.done` marker. S0 to S2 build state in `/content`, which a
runtime reset wipes, so after a reset they run again, at the commit recorded in `env.json`. S4 skips each
type that already has its `b5_<type>.done` marker.

## What lands where

Drive, `MyDrive/phantomjam/runs/<run-id>/`: `run_log.txt` (everything), `env.json`, `run_config.json`,
`timings.json`, `stage_<n>.done`, `gates/` (S1 to S3 results, pytest JUnit XML), `b5_train_<type>.log`,
`out/` (every output at its repo path), `colab_run_<run-id>.md` (the report), `push.json`. On a failure:
`FAILED.md` (stage, error, traceback, last output) and nothing is committed.

Repo (full run only): `Results/models/baseline5_registered/` (`{type}_seed_0.pt`, `.csv`,
`run_record_{type}.json`), `Results/baselines_scores/` (`pass1_v1.csv`, `pass1_v2.csv`, `pass1_v3.csv`,
`pass1_v4_final.csv`, `pass1_v4_final_by_type.csv`, `pass1_v4_verdict.json`, `dhat_v1.csv` to
`dhat_v3.csv`, `dhat_v4_final.csv`, `dhat_v4_main_early.csv`, `dhat_v4_simulated_start_check.csv`,
`within_type_exploratory_v4_final.csv`, `pass1_summary.json`), `Results/closed_loop/`,
`Results/exploratory/`, `Docs/colab_run_<run-id>.md`, `Docs/person2_progress.md`.

**Before you pull the results on the PC:** the untracked local folder `Results/models/baseline5_registered/`
(a partial CPU run from session 4) must be moved aside first, or `git pull` stops on the untracked files
it would overwrite.

## Readings the job fixes (also listed in every report)

- D_hat for v1 to v3 runs each version's own measure function on the simulated speed (start level and dip
  both from the simulation). The committed v4 replays take the start level from the recorded
  `foll_start`; the primary v4 table keeps that rule and the report adds v4 through `version_replay` as a
  diagnostic.
- v3: a simulated speed still falling at the cap keeps its lowest speed and is counted (as the config
  fixes for v4; HANDOFF left it open for v3).
- B1 and B2 are refitted on each version's own training labels for v1 to v3.
- Frame equality: bit-identical first; otherwise equal in every non-float column and within 1e-9 in every
  float column, reported as "not bit-identical".
- R5/R4 pair set: scored pairs with a measured D (dead band included), all splits; the stricter
  grows/dies-only set is reported alongside. Closed-loop "completed": every simulated state of the window
  is finite.
