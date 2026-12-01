#!/bin/bash
cd "/mnt/c/Users/Anvay 4/Downloads/DL/work"
export PYTHONPATH=Src
PY=/home/anvay_4/dl_gpu/bin/python
$PY -u -m phantomjam.stage9.train_attn --variant vehicle --out Results/stage9 --steps 150 --max-epochs 80 > Results/stage9/logs/attn_vehicle.log 2>&1
$PY -u -m phantomjam.stage9.train_attn --variant novehicle --out Results/stage9 --steps 150 --max-epochs 80 > Results/stage9/logs/attn_novehicle.log 2>&1
