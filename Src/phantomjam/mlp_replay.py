"""Pair-mode replay of the recorded leader for any acceleration model mu(gap, dv, v) from a checkpoint.

Same events, windows, integrator and D rule (amendment 3, v4, rule R2) as Baseline 3: the simulation
itself is idm_replay.simulate_pair / replay_event_pair, which take the acceleration law as a callable.
Semi-implicit Euler at 0.1 s, recorded leader, speed clipped at 0, D_hat = simulated depth / lead_depth.

Checkpoints are those written by train.py: dict with model_state_dict, input_mean, input_std. The model
class is detected from the state dict (softplus-positive 'layer1.raw_weight' -> MonotoneAccelerationMLP,
'net.0.weight' -> UnconstrainedAccelerationMLP). D_hat per seed is deterministic (noise off); the
ensemble column is the MEAN OF PER-SEED D_hat, the same as the committed baseline5 file.

    python -m phantomjam.mlp_replay --dir Results/models/baseline5_cf_stability_mlp --out <csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import resolve
from .idm_replay import replay_event_pair
from .monotone_mlp import MonotoneAccelerationMLP
from .unconstrained_mlp import UnconstrainedAccelerationMLP

CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    if "layer1.raw_weight" in state:
        cls = MonotoneAccelerationMLP
    elif "net.0.weight" in state:
        cls = UnconstrainedAccelerationMLP
    else:
        raise ValueError(f"Unknown checkpoint layout in {path}")
    model = cls(input_mean=ckpt["input_mean"], input_std=ckpt["input_std"])
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def accel_fn_from_model(model):
    """Wrap a torch model taking [gap, dv, v] as a scalar accel_fn(gap, speed, dv) (float32 forward)."""
    @torch.no_grad()
    def accel(gap, speed, dv):
        x = torch.tensor([[gap, dv, speed]], dtype=torch.float32)
        return float(model(x)[0])
    return accel


def group_pairs(pairs):
    return {key: g for key, g in pairs.groupby(["run_id", "file", "position", "controller_type"],
                                               sort=False, observed=True)}


def replay_events(accel_by_type, pairs, test_events, groups=None):
    """D_hat for every event row. accel_by_type: controller_type -> accel_fn(gap, speed, dv)."""
    groups = groups if groups is not None else group_pairs(pairs)
    rows = []
    for _, ev in test_events.iterrows():
        key = (str(ev["run_id"]), str(ev["file"]), int(ev["position"]), str(ev["controller_type"]))
        out = {"event_id": ev["event_id"], "pair_id": int(ev["position"]),
               "controller_type": key[3], "D_hat": np.nan, "nonpositive_gaps": np.nan,
               "replay_status": "ok"}
        try:
            d, sim = replay_event_pair(groups[key], ev, None, accel_fn=accel_by_type[key[3]])
            out["D_hat"], out["nonpositive_gaps"] = d, sim["nonpositive_gaps"]
        except Exception as exc:  # recorded, not hidden
            out["replay_status"] = f"error: {type(exc).__name__}: {exc}"
        rows.append(out)
    return pd.DataFrame(rows)


def load_test_events():
    ev = pd.read_parquet(resolve("Data/processed/astazero/events_v4.parquet"))
    return ev[ev["split"].eq("test")].copy()


def replay_checkpoint_dir(ckpt_dir, seeds=(0, 1, 2, 3, 4)):
    """Replay every {type}_seed_{k}.pt in ckpt_dir; returns one wide frame like the committed baseline5 file."""
    pairs = pd.read_parquet(resolve("Data/processed/astazero/pairs.parquet"))
    test = load_test_events()
    groups = group_pairs(pairs)
    base = test[["event_id", "position", "run_id", "controller_type", "D", "label", "scored"]].copy()
    base.insert(1, "pair_id", base["position"].astype(int))
    base = base.reset_index(drop=True)
    cols = []
    for seed in seeds:
        accel = {}
        for ctype in CONTROLLER_TYPES:
            model, _ = load_model(Path(ckpt_dir) / f"{ctype}_seed_{seed}.pt")
            accel[ctype] = accel_fn_from_model(model)
        r = replay_events(accel, pairs, test, groups)
        base[f"D_hat_seed_{seed}"] = r["D_hat"].to_numpy()
        base[f"nonpositive_gaps_seed_{seed}"] = r["nonpositive_gaps"].to_numpy()
        cols.append(f"D_hat_seed_{seed}")
        print(f"seed {seed}: {int(r['D_hat'].notna().sum())} of {len(r)} replayed", flush=True)
    base["D_hat_ensemble"] = base[cols].mean(axis=1)
    base["valid_seeds"] = base[cols].notna().sum(axis=1)
    base["replay_status"] = "ok"
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with {type}_seed_{k}.pt checkpoints")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    df = replay_checkpoint_dir(resolve(a.dir), a.seeds)
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
