"""Registered Baseline 5: unconstrained cf-stability MLP (3-64-64-1 tanh), one model per controller type, seed 0.

Reuses train.train_one_model and training_data (same data, early-stopping sets, losses, optimiser loop);
only the network differs (UnconstrainedAccelerationMLP). Every setting is read from
Configs/baselines.toml [baseline5_cf_stability_mlp.train]; nothing is chosen here.

    python -m phantomjam.train_baseline5                                  # full run, all types
    python -m phantomjam.train_baseline5 --types human --epochs 1 --out <scratch dir>   # timing only
Writes {type}_seed_0.pt/.csv and run_record_{type}.json (config, seed, git commit, history, runtime).
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from .config import load_config, resolve
from .splits import assign_split
from .train import get_device, train_one_model
from .training_data import prepare_all_datasets
from .unconstrained_mlp import UnconstrainedAccelerationMLP

DEFAULT_OUT = "Results/models/baseline5_registered"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=resolve("."), text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=["human", "ACC-min", "ACC-max"])
    ap.add_argument("--epochs", type=int, default=None, help="override max_epochs (timing runs only)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--pairs", default=None, help="pairs.parquet path (default: Configs/data.toml)")
    args = ap.parse_args()

    data_cfg = load_config("Configs/data.toml")
    b5 = load_config("Configs/baselines.toml")["baseline5_cf_stability_mlp"]
    train_cfg = dict(b5["train"])
    if args.epochs is not None:
        train_cfg["max_epochs"] = args.epochs
    dt = float(data_cfg["sampling"]["dt"])
    device = get_device(train_cfg["device"])
    seed = int(train_cfg["seed"])
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_parquet(resolve(args.pairs or data_cfg["paths"]["pairs"]))
    split_labels = assign_split(pairs, load_config("Configs/splits/by_run_time_blocks.toml"))
    datasets = prepare_all_datasets(pairs, split_labels)
    print(f"device {device}, dt {dt}, seed {seed}, out {out}", flush=True)

    for ctype in args.types:
        ds = datasets[ctype]
        t0 = time.perf_counter()
        _, history = train_one_model(dataset=ds, train_config=train_cfg, dt=dt, seed=seed, output_dir=out,
                                     device=device, model_factory=UnconstrainedAccelerationMLP)
        runtime = time.perf_counter() - t0
        record = {
            "model": "baseline5 registered: unconstrained cf-stability MLP, 3-64-64-1 tanh",
            "controller_type": ctype, "seed": seed, "git_commit": git_commit(),
            "config_file": "Configs/baselines.toml [baseline5_cf_stability_mlp]",
            "train_config": train_cfg, "model_config": b5["model"],
            "validation_source": ds.validation_source,
            "rows": {"train": len(ds.train), "validation": len(ds.validation), "buffer": len(ds.buffer)},
            "epochs_run": len(history), "best_val_total": min(h["val_total"] for h in history),
            "runtime_s": runtime, "device": str(device),
            "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                            else platform.processor() or platform.machine()),
            "torch_threads": torch.get_num_threads(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torch_cuda": torch.version.cuda},
            "history": history,
        }
        (out / f"run_record_{ctype}.json").write_text(json.dumps(record, indent=2, default=float))
        print(f"{ctype}: {len(history)} epochs in {runtime:.1f} s", flush=True)


if __name__ == "__main__":
    main()
