"""Stage-3 registry injection into the (unedited) stage2 machinery.

`install()` (idempotent, per process) does, at runtime and in memory only:
  * stage2.train.build_model     -> build_model3  (adds model="gru"; gap_barrier_weight>0 for mlp/gru)
  * stage2.train.DEFAULTS        += gap_barrier_weight=0.0, gap_barrier_smin=2.0 (in-place dict update)
  * stage2.train.code_hashes     -> includes stage3/*.py hashes in every manifest
  * stage2.sweep.MODELS          += "gru";  stage2.sweep.load_config validates via load_config3 (below)
  * stage2.evaluate.model_from_npz -> model_from_npz3 (loads gru params.npz); evaluate.load_config, OUT
  * stage2.evaluate.load_stage1_preds -> also resolves "s2:NAME" comparators from Results/stage2/predictions
Spawned sweep workers call install() themselves (stage3.worker). Nothing on disk in stage2 changes.
Barrier with lag/history models is not implemented (raises).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

STAGE3_DIR = Path(__file__).resolve().parent
WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage3"
S2_OUT = WORK / "Results" / "stage2"
DEFAULT_GRU_L = 30
_STATE = {"s2_dir": S2_OUT}


def build_model3(cfg: dict, mean, std, dtype=np.float32):
    from phantomjam.stage2 import nets as N2
    from phantomjam.stage3.barrier import BarrierMLPModel
    from phantomjam.stage3.gru import GRUModel
    kind = cfg.get("model", "mlp")
    w, smin = float(cfg.get("gap_barrier_weight", 0.0)), float(cfg.get("gap_barrier_smin", 2.0))
    if w < 0:
        raise ValueError("gap_barrier_weight must be >= 0")
    if kind == "gru":
        if cfg.get("weights", "unconstrained") != "unconstrained":
            raise ValueError("gru model is unconstrained only")
        return GRUModel(mean, std, dtype, L=cfg.get("history_len", DEFAULT_GRU_L), hidden=cfg.get("hidden", 36),
                        gap_barrier_weight=w, gap_barrier_smin=smin)
    if w != 0.0:
        if kind != "mlp":
            raise NotImplementedError(f"gap barrier is implemented for mlp and gru only, not {kind}")
        return BarrierMLPModel(cfg["weights"], mean, std, dtype, w, smin)
    return N2.build_model(cfg, mean, std, dtype)           # w == 0: the unchanged stage2 objects (bit-identical)


def model_from_npz3(z, dtype=np.float32):
    from phantomjam.stage2 import nets as N2
    from phantomjam.stage3.gru import GKEYS, GRUModel
    kind = str(z["model"]) if "model" in z.files else "mlp"
    if kind != "gru":
        return N2.model_from_npz(z, dtype)
    model = GRUModel(z["input_mean"], z["input_std"], dtype, L=int(z["history_len"]), hidden=int(z["hidden"]))
    return model, {k: np.asarray(z[k], dtype=dtype) for k in GKEYS}


def code_hashes3() -> dict:
    from phantomjam.stage2 import train as T2
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE3_DIR.glob("*.py"))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"combined": combined, "files": files, "stage2": _orig_code_hashes()}


_ORIG = {}


def _orig_code_hashes():
    return _ORIG["code_hashes"]()


def load_config3(path) -> dict:
    """stage2 load_config (with 'gru' allowed) + validation; a gru entry without history_len gets L=30."""
    from phantomjam.stage1.sweep import load_config as raw_load
    from phantomjam.stage2 import sweep as S2
    raw, cfg = raw_load(path), _ORIG["load_config"](path)
    for rr, r in zip(raw["runs"], cfg["runs"]):
        if r["model"] == "gru":
            if "history_len" not in rr:
                r["history_len"] = DEFAULT_GRU_L
            if r["weights"] != "unconstrained":
                raise ValueError(f"{r['id']}: gru model is unconstrained")
        if float(r["gap_barrier_weight"]) < 0:
            raise ValueError(f"{r['id']}: gap_barrier_weight must be >= 0")
        if float(r["gap_barrier_weight"]) > 0 and r["model"] not in ("mlp", "gru"):
            raise ValueError(f"{r['id']}: gap barrier only for mlp/gru")
    return cfg


def _s2_pred_loader(orig):
    def load(s1_dir, name, key):
        if str(name).startswith("s2:"):
            # orig reads <dir>/predictions/<name>_...csv: hand it the stage2 results root
            return orig(Path(_STATE["s2_dir"]), name[3:], key)
        return orig(s1_dir, name, key)
    return load


def install(s2_dir=None):
    from phantomjam.stage2 import evaluate as E2, sweep as S2, train as T2
    if s2_dir is not None:
        _STATE["s2_dir"] = Path(s2_dir)
    if _ORIG:
        return
    _ORIG.update(code_hashes=T2.code_hashes, load_config=S2.load_config, load_stage1_preds=E2.load_stage1_preds)
    T2.build_model = build_model3
    T2.DEFAULTS.setdefault("gap_barrier_weight", 0.0)
    T2.DEFAULTS.setdefault("gap_barrier_smin", 2.0)
    T2.code_hashes = code_hashes3
    if "gru" not in S2.MODELS:
        S2.MODELS = tuple(S2.MODELS) + ("gru",)
    S2.load_config = load_config3                       # (S2 module global; evaluate holds its own reference below)
    E2.load_config = load_config3
    E2.model_from_npz = model_from_npz3
    E2.load_stage1_preds = _s2_pred_loader(_ORIG["load_stage1_preds"])
    E2.OUT = OUT
