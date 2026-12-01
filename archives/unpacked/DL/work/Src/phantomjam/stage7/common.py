"""U-ft fitting / loading helpers (wraps stage6 train_mlp; stage6 files untouched)."""
from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np

from phantomjam.stage1 import data as D
from phantomjam.stage1.evaluate import load_net
from phantomjam.stage6 import train as T6
from phantomjam.stage6.common import VEHICLES, ClassSystem

STAGE7_DIR = Path(__file__).resolve().parent
WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage7"
S1_OUT = WORK / "Results" / "stage1"
S4_CV = WORK / "Results" / "stage4" / "cv"
S6_OUT = WORK / "Results" / "stage6"
DEFAULTS = {**T6.DEFAULTS, "model": "u-ft"}


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE7_DIR.glob("*.py"))}
    return {"combined": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files,
            "stage6": T6.code_hashes()["combined"]}


def load_config(path) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    runs = []
    for r in cfg["run"]:
        e = {**DEFAULTS, **cfg.get("defaults", {}), **r}
        if e["model"] != "u-ft":
            raise ValueError(f"{e['id']}: stage7 only supports model 'u-ft'")
        e.setdefault("controllers", ["human", "ACC-min", "ACC-max"])
        e.setdefault("seeds", [0, 1, 2, 3, 4])
        runs.append(e)
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run ids")
    cv = cfg.get("cv", {})
    for cid in cv.get("configs", []):
        if cid not in ids:
            raise ValueError(f"cv config {cid} not defined in [[run]]")
    return {"defaults": cfg.get("defaults", {}), "runs": runs, "cv": cv}


def fit_u(entry: dict, controller: str, seed: int, arr_type: D.ControllerArrays, parent_dir: Path, log=None):
    """Fine-tune the parent type net on ALL rows of the type (no vehicle split). Returns (res, arr_used, extra)."""
    params, pm, ps = T6.load_parent(parent_dir)
    if not (np.allclose(pm, arr_type.mean, rtol=1e-6, atol=1e-6) and np.allclose(ps, arr_type.std, rtol=1e-6, atol=1e-6)):
        raise ValueError(f"parent normalisation {parent_dir} differs from the data's type-level mean/std")
    a = copy.copy(arr_type)                                  # shallow copy: do not mutate the caller's (cached) arrays
    a.mean, a.std = pm, ps
    res = T6.train_mlp(a, entry, int(seed), log=log, init_params=params, include_init=bool(entry.get("include_parent", True)))
    return res, a, {"parent_dir": str(parent_dir), "gradient_steps_run": res["epochs_run"] * int(entry["steps_per_epoch"]),
                    "gradient_steps_to_best": res["best_epoch"] * int(entry["steps_per_epoch"])}


def run_name(controller: str, seed: int) -> str:
    return T6.slot_name(controller, None, seed)


def load_type_system(entry: dict, root: Path, controllers, seed: int, prefix: str = ""):
    """ClassSystem with ONE net per type shared by the four vehicles, or None if a fit is missing."""
    nets = {}
    for c in controllers:
        d = T6.run_dir(root, entry["id"], prefix + run_name(c, seed))
        if not T6.is_complete(d):
            return None
        nets[c] = load_net(d)
    return ClassSystem({(c, v): nets[c] for c in nets for v in VEHICLES})
