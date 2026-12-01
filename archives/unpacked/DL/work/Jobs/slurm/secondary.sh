#!/bin/bash
#SBATCH --job-name=phantom-secondary
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/siddharth.singh.ug24/hpc/logs/secondary-%j.log
set -euo pipefail
source "$HOME/hpc/activate.sh"
cd "$HOME/phantom-jam-gns"
export MPLBACKEND=Agg
# This scheduled task uses CPUs only; it does not reserve a GPU.
if [ "$#" -eq 0 ]; then
    set -- --prepare
fi
python -m phantomjam.secondary "$@"
