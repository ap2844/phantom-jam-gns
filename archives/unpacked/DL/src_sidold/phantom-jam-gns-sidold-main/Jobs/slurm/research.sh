#!/bin/bash
#SBATCH --job-name=phantom-audit
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/siddharth.singh.ug24/hpc/logs/research-%j.log
set -euo pipefail
source "$HOME/hpc/activate.sh"
cd "$HOME/phantom-jam-gns"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLBACKEND=Agg
python -m phantomjam.experiment "$@"
