# Reproduce or resume

Use the validated HPC module Python3.13.5 (module name python/3.15.5),
torch2.13.0+cu130, and requirements-hpc.txt. Keep the provided cluster GPU build.
The original requirements.txt is preserved; its numpy pin differs from this tested
HPC stack. Two Windows golden fingerprints fail even on untouched upstream; do
not change expected hashes. HPC tests and frozen reconstruction are authoritative
for the executed runs, not a claim of universal bytewise cross-platform identity.

## Setup and data
```bash
module load python/3.15.5
python3 -m venv --system-site-packages ~/envs/hpc
source ~/envs/hpc/bin/activate
pip install -r requirements-hpc.txt
pip install -e . --no-build-isolation
python -m phantomjam.download --campaign astazero
```
Run preprocessing and tests inside a scheduled CPU job, or inside a GPU allocation:
```bash
python -m phantomjam.load_openacc
python -m phantomjam.events_v4 --campaign astazero
python -m pytest -q
```
Expected539147rows/867chunks;59events234validD;171growing14dying49undecided.
Test21events84pairs:63/7/14. No frozen rules are modified.

## Current authorized HPC execution
```bash
ssh siddharth.singh.ug24@10.1.45.201
cd ~/phantom-jam-gns
source ~/hpc/activate.sh
squeue -u "$USER"
```
One GPU per user is the observed courseQoS restriction. CPU jobs can coexist with
the GPU job up to the two-running-job limit; no other person's account is used.

## Models, baselines, audit and finalization
```bash
# Resumable fixed100epoch audit,95unique models (5zero+6levels*3arms*5seeds).
sbatch Jobs/slurm/research.sh --seeds 0,1,2,3,4
# Development/pilot training keeps early stopping enabled.
python -m phantomjam.training --mode zero --eta 0 --seed 0
# Schedule these computation commands through Slurm, not on the login node:
python -m phantomjam.baseline3_idm
python -m phantomjam.baseline4
python -m phantomjam.baseline5 --device cuda
python -m phantomjam.finalize --historical
python -m phantomjam.report --out-dir /path/to/outputs
```
The worker resumes optimizer/RNG state and skips only completed compliant runs.
Old early-stopped outputs are preserved in Results/pilot_early_stopping. best.pt
uses clean-validation selection; last.pt supplies fixed-final sensitivity.
Manifests store actual epochs/steps and source/data hashes. The finalizer must run
after all baseline outputs and95controlled runs exist. Do not infer completion
from source code or job submission alone. Resume commands can reuse existing
Results/runs directories; do not restart or alter interventions based on test scores.

Secondary UGA preparation is independent, with no UGA training or tuning:
```bash
sbatch Jobs/slurm/secondary.sh --prepare
sbatch Jobs/slurm/secondary.sh --evaluate
```
At checkpoint the cluster could not resolve drive.google.com; this is a recorded
download blocker, not evidence of an inaccessible or missing public archive.
An authorized original archive can be reused without changing conversion rules.
CARMA has no frozen test pairs; CATS ACC has no usable frozen events.

## Handoff state
Read STATE.md first, then TASKS.md, Docs/implementation_audit.md and
Results/learned/checkpoint_status.json. The user authorized publishing the checkpoint
to their GitHub fork on27Nov2026; publication outcome is reported in the chat.
Large datasets/checkpoints remain outside Git and are preserved on the HPC.
