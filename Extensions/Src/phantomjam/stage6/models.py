"""Loading fitted Stage-6 nets from run directories and assembling replay systems."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from phantomjam.stage0.common import TYPES
from phantomjam.stage1.evaluate import load_net
from phantomjam.stage1.nets import AccNet, BoundNet
from phantomjam.stage6 import emb as E
from phantomjam.stage6.common import VEHICLES, ClassSystem, EmbSystem
from phantomjam.stage6.train import is_complete, run_dir, slot_name


def load_emb(d: Path) -> E.BoundEmbSlot:
    z = np.load(Path(d) / "params.npz")
    net = E.EmbNet(z["input_mean"], z["input_std"], np.float32)
    return E.BoundEmbSlot(net, {k: z[k].astype(np.float32) for k in E.KEYS})


def load_mlp(d: Path) -> BoundNet:
    return load_net(Path(d))


def slot_dirs(entry: dict, root: Path, controller: str, seed: int, prefix: str = ""):
    """{vehicle or None: run dir} for one (config, controller, seed)."""
    if entry["model"] == "v-emb":
        return {None: run_dir(root, entry["id"], prefix + slot_name(controller, None, seed))}
    return {v: run_dir(root, entry["id"], prefix + slot_name(controller, v, seed)) for v in VEHICLES}


def load_controller(entry: dict, root: Path, controller: str, seed: int, prefix: str = ""):
    """Per-controller fitted object or None when any needed fit is missing.
    v-emb -> BoundEmbSlot ; v-roll / v-ft -> {vehicle: BoundNet}."""
    dirs = slot_dirs(entry, root, controller, seed, prefix)
    if not all(is_complete(d) for d in dirs.values()):
        return None
    if entry["model"] == "v-emb":
        return load_emb(dirs[None])
    return {v: load_mlp(d) for v, d in dirs.items()}


def build_system(entry: dict, parts: dict):
    """parts {controller: object from load_controller} -> replay system taking c in 0..11."""
    if entry["model"] == "v-emb":
        return EmbSystem(dict(parts))
    return ClassSystem({(c, v): f for c, per in parts.items() for v, f in per.items()})


def type_shared_system(nets: dict) -> ClassSystem:
    """12 slots all pointing at one net per type (== the plain stage-1 type system)."""
    return ClassSystem({(c, v): nets[c] for c in nets for v in VEHICLES})
