"""Acceleration laws of the models replayed in chain mode, as batch callables.

A law maps x[n, 3] float32 = [gap, dv, v] (dv = v_ahead - v) to a[n]; each row has a fixed slot
(controller type, and follower vehicle for the per-vehicle models).

The Extensions models are read from their stored weights. Only two numpy-only files of the mirrored
code are loaded, by file path and under other module names, so the mirrored package `phantomjam` (and
the scipy stand-in that importing its stage0 registers) never enters this process.
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np

from .config import resolve

TYPES = ("human", "ACC-min", "ACC-max")
VEHICLE_SHORT = {"Audi(A6)": "Audi", "BMW(X5)": "BMW", "Mercedes(AClass)": "Mercedes",
                 "Tesla(Model3)": "Tesla"}
EXT = "Extensions/Results"

# name -> (kind, folder, seeds, per vehicle)
MODELS = {
    "V-ft": ("net", f"{EXT}/stage6/runs/V-ft", (0, 1, 2, 3, 4), True),
    "cf-V-ft": ("net", f"{EXT}/stage11/runs/cf-V-ft", (0, 1, 2, 3, 4), True),
    "U-roll": ("net", f"{EXT}/stage1/runs/U-roll", (0, 1, 2, 3, 4), False),
    "U-ft": ("net", f"{EXT}/stage7/runs/U-ft", (0, 1, 2, 3, 4), False),
    "IDM-veh": ("idm", f"{EXT}/stage11/runs/IDM-veh", (0,), True),
    "IDM-type": ("idm", f"{EXT}/stage11/runs/IDM-type", (0,), False),
    "B5reg": ("torch", "Results/models/baseline5_registered", (0,), False),
    "main": ("torch", "Results/models/baseline5_cf_stability_mlp", (0, 1, 2, 3, 4), False),
}
_MODULES: dict = {}


def _extension_module(name: str, rel: str):
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, resolve(f"Extensions/Src/phantomjam/{rel}"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[name] = mod
    return _MODULES[name]


def slot_key(model: str, controller: str, vehicle: str) -> tuple:
    return (str(controller), str(vehicle) if MODELS[model][3] else None)


def load_slot(model: str, seed: int, controller: str, vehicle: str | None):
    """Callable x[m, 3] float32 -> a[m] for one slot of one seed."""
    kind, folder, _, _ = MODELS[model]
    stem = controller if vehicle is None else f"{controller}_{VEHICLE_SHORT[vehicle]}"
    if kind == "net":
        nets = _extension_module("ext_stage1_nets", "stage1/nets.py")
        z = np.load(resolve(f"{folder}/{stem}_seed{seed}/params.npz"))
        net = nets.AccNet(str(z["variant"]), z["input_mean"], z["input_std"], np.float32)
        return nets.BoundNet(net, {k: z[k].astype(np.float32) for k in nets.KEYS})
    if kind == "idm":
        idm = _extension_module("ext_stage11_idm", "stage11/idm.py")
        fit = json.loads(resolve(f"{folder}/{stem}_seed{seed}/fit.json").read_text())
        return idm.IDMSlot(fit["parameters"])
    import torch

    from .mlp_replay import load_model
    net, _ = load_model(resolve(f"{folder}/{controller}_seed_{seed}.pt"))

    @torch.no_grad()
    def forward(x):
        # one row per call, as the stored pair-mode replay (mlp_replay.accel_fn_from_model)
        return np.array([float(net(torch.from_numpy(row[None, :].copy()))[0]) for row in x], dtype=np.float64)
    return forward


class SlotLaw:
    """f(x[n, 3]) -> a[n], row i answered by slot keys[i]. Rows of one slot are evaluated in one call."""

    def __init__(self, keys: list, slots: dict):
        self.n = len(keys)
        self.groups = [(slots[k], np.flatnonzero([q == k for q in keys])) for k in sorted(slots, key=str)]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if len(x) != self.n:
            raise ValueError("batch size differs from the number of slots given")
        out = np.full(self.n, np.nan)
        for f, rows in self.groups:
            out[rows] = f(x[rows])
        return out


def make_law(model: str, seed: int, controllers, vehicles) -> SlotLaw:
    keys = [slot_key(model, c, v) for c, v in zip(controllers, vehicles)]
    return SlotLaw(keys, {k: load_slot(model, seed, *k) for k in set(keys)})
