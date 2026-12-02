"""Derivative signs of all 15 trained monotone checkpoints (5 seeds x 3 controller types) by autograd, on a
3-D grid covering each type's training range of (gap, dv, v). Needs the local pair table and the checkpoints;
skipped when they are absent (data is never committed)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from phantomjam.config import load_config, resolve
from phantomjam.mlp_replay import load_model
from phantomjam.splits import assign_split
from phantomjam.training_data import prepare_all_datasets

CKPT_DIR = Path(resolve("Results/models/baseline5_cf_stability_mlp"))
PAIRS = Path(resolve(load_config("Configs/data.toml")["paths"]["pairs"]))
TYPES = ["human", "ACC-min", "ACC-max"]
SEEDS = [0, 1, 2, 3, 4]
N_GRID = 21

pytestmark = pytest.mark.skipif(not (PAIRS.exists() and CKPT_DIR.exists()), reason="local data or checkpoints absent")


@pytest.fixture(scope="module")
def grids():
    pairs = pd.read_parquet(PAIRS)
    ds = prepare_all_datasets(pairs, assign_split(pairs, load_config("Configs/splits/by_run_time_blocks.toml")))
    out = {}
    for t in TYPES:
        tr = ds[t].train
        axes = [np.linspace(tr[c].min(), tr[c].max(), N_GRID) for c in ("gap", "dv", "v")]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        out[t] = np.vstack([g, tr[["gap", "dv", "v"]].to_numpy()])      # grid plus every training state
    return out


@pytest.mark.parametrize("ctype", TYPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_checkpoint_derivative_signs(ctype, seed, grids):
    model, _ = load_model(CKPT_DIR / f"{ctype}_seed_{seed}.pt")
    model = model.double()
    x = torch.tensor(grids[ctype], dtype=torch.float64, requires_grad=True)
    g = torch.autograd.grad(model(x).sum(), x)[0]
    d_gap, d_dv, d_v = g[:, 0], g[:, 1], g[:, 2]
    assert d_gap.min().item() >= -1e-12, f"da/ds min {d_gap.min().item()}"
    assert d_dv.min().item() >= -1e-12, f"da/ddv min {d_dv.min().item()}"
    assert d_v.max().item() <= 1e-12, f"da/dv max {d_v.max().item()}"
