#!/bin/bash
cd "/mnt/c/Users/Anvay 4/Downloads/DL/work"
export PYTHONPATH=Src
/home/anvay_4/dl_gpu/bin/python -u -m phantomjam.stage9.train_task1 --out Results/stage9 > Results/stage9/logs/task1.log 2>&1
