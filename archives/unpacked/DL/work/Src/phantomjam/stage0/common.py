"""Paths and small helpers shared by the Stage 0 modules."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import phantomjam.stage0  # noqa: F401  (installs the scipy shim before frozen modules import scipy)
from phantomjam.config import repo_root

WORK = Path(repo_root()).resolve()
DL = WORK.parent
SID = DL / "src_sidold" / "phantom-jam-gns-sidold-main"
SUB = DL / "src_main" / "phantom-jam-gns-main"
SUB_MODELS = SUB / "Results" / "models"
CKPT_DIR = SUB_MODELS / "baseline5_cf_stability_mlp"
OUT = WORK / "Results" / "stage0"
INPUTS = WORK / "Inputs"
HANDOFF = DL / "HANDOFF_STAGE0.md"

TYPES = ("human", "ACC-min", "ACC-max")
SEEDS = (0, 1, 2, 3, 4)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(o):
    """Convert numpy / NaN content for json.dumps (NaN -> null; nothing is dropped)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def log_handoff(step: str, text: str) -> None:
    """Append a dated entry to HANDOFF_STAGE0.md (append only)."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(HANDOFF, "a", encoding="utf-8") as f:
        f.write(f"- {stamp} (Sonnet agent) {step}: {text}\n")
