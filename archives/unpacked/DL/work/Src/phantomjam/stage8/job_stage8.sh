#!/bin/bash
# Stage 8 HPC job. Usage: sbatch --job-name=s8_A job_stage8.sh "0 1 2"     (seeds as ONE quoted argument)
# rules: account courses, qos course, partition rtx (never h200), 1 GPU slice, <= 12 h.
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/siddharth.singh.ug24/dl_stage8/logs/%x-%j.log
set -e
SEEDS="${1:-0 1 2 3 4}"
export PYTHONPATH=$HOME/dl_stage8/code
export OMP_NUM_THREADS=4
cd $HOME/dl_stage8
echo "host $(hostname) start $(date) seeds=$SEEDS"
nvidia-smi -L || true
# resumable: finished fits (manifest.json present) are skipped; U-roll-T per seed first, then V-ft-T of that seed
$HOME/envs/hpc/bin/python -u -m phantomjam.stage8.torch_train --seeds $SEEDS \
    --pairs $HOME/dl_stage8/data/astazero/pairs.parquet --out $HOME/dl_stage8/out
echo "end $(date)"
