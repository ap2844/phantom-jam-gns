"""Stage-5 registry injection (in memory only; no stage0-4 file is edited).

install() (idempotent, per process): first stage3.registry.install() (stage2 hooks), then
  * stage2.train.build_model      -> build_model5: model "gru"/"lstm" -> stage5.rnn.FastRNNModel (same params/semantics as
                                     the stage3 GRU, LSTM added); model "mlp" with penalty_kind in {cf, sign} and
                                     penalty_weight > 0 -> stage5.penalty.PenaltyMLPModel; everything else -> stage3 builder
                                     (penalty_weight == 0 / penalty_kind "none" returns the UNCHANGED stage2 MLPModel => bit-identical)
  * stage2.train.DEFAULTS         += penalty_kind="none", penalty_weight=0.0, penalty_margin=0.5, penalty_states=4096,
                                     penalty_n_eq=16, penalty_vmin=5, penalty_vmax=30, rnn_mode="persistent", rnn_block=256
  * stage2.train.code_hashes      -> adds stage5/*.py hashes to every manifest
  * stage2.sweep.MODELS           += "lstm";  stage2.sweep/evaluate.load_config -> load_config5
  * stage2.evaluate.model_from_npz-> model_from_npz5 (gru/lstm -> fast classes; rnn_mode override via set_rnn_mode)
  * stage2.evaluate.OUT           -> Results/stage5
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

STAGE5_DIR = Path(__file__).resolve().parent
WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage5"
RNN = ("gru", "lstm")
PEN_DEFAULTS = {"penalty_kind": "none", "penalty_weight": 0.0, "penalty_margin": 0.5, "penalty_states": 4096,
                "penalty_n_eq": 16, "penalty_vmin": 5.0, "penalty_vmax": 30.0, "rnn_mode": "persistent",
                "rnn_block": 256}
_ST = {"installed": False, "rnn_mode": None}


def set_rnn_mode(mode):
    """Replay-time override (evaluate --rnn-mode window_reset)."""
    _ST["rnn_mode"] = mode


def build_model5(cfg: dict, mean, std, dtype=np.float32):
    from phantomjam.stage3.registry import build_model3
    from phantomjam.stage5.penalty import PenaltyMLPModel
    from phantomjam.stage5.rnn import FastRNNModel
    kind = cfg.get("model", "mlp")
    if kind in RNN:
        if cfg.get("weights", "unconstrained") != "unconstrained":
            raise ValueError("rnn models are unconstrained only")
        return FastRNNModel(kind, mean, std, dtype, L=cfg.get("history_len", 30), hidden=cfg.get("hidden", 64),
                            gap_barrier_weight=cfg.get("gap_barrier_weight", 0.0),
                            rnn_mode=cfg.get("rnn_mode", "persistent"), block=cfg.get("rnn_block", 256))
    pk, pw = cfg.get("penalty_kind", "none"), float(cfg.get("penalty_weight", 0.0))
    if pk != "none" and pw != 0.0:
        if kind != "mlp":
            raise ValueError("penalty only for mlp")
        if float(cfg.get("gap_barrier_weight", 0.0)) != 0.0:
            raise ValueError("penalty and gap barrier are not combined")
        return PenaltyMLPModel(cfg["weights"], mean, std, dtype, penalty_kind=pk, penalty_weight=pw,
                               penalty_margin=cfg.get("penalty_margin", 0.5), penalty_states=cfg.get("penalty_states", 4096),
                               penalty_n_eq=cfg.get("penalty_n_eq", 16), penalty_vmin=cfg.get("penalty_vmin", 5.0),
                               penalty_vmax=cfg.get("penalty_vmax", 30.0))
    return build_model3(cfg, mean, std, dtype)


def model_from_npz5(z, dtype=np.float32):
    from phantomjam.stage3.registry import model_from_npz3
    from phantomjam.stage5.rnn import GKEYS, FastRNNModel
    kind = str(z["model"]) if "model" in z.files else "mlp"
    if kind not in RNN:
        return model_from_npz3(z, dtype)
    model = FastRNNModel(kind, z["input_mean"], z["input_std"], dtype, L=int(z["history_len"]), hidden=int(z["hidden"]),
                         rnn_mode=_ST["rnn_mode"] or "persistent")
    return model, {k: np.asarray(z[k], dtype=dtype) for k in GKEYS}


def code_hashes5() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE5_DIR.glob("*.py"))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {**_ST["prev_hashes"](), "stage5": {"combined": combined, "files": files}}


def load_config5(path) -> dict:
    from phantomjam.stage1.sweep import load_config as raw_load
    cfg = _ST["prev_load"](path)
    raw = raw_load(path)
    for rr, r in zip(raw["runs"], cfg["runs"]):
        for k, v in PEN_DEFAULTS.items():
            r.setdefault(k, v)
        if r["model"] in RNN:
            if "history_len" not in rr:
                r["history_len"] = 30
            if "hidden" not in rr:
                r["hidden"] = 64
            if r["weights"] != "unconstrained":
                raise ValueError(f"{r['id']}: rnn models are unconstrained")
            if r["rnn_mode"] != "persistent":
                raise ValueError(f"{r['id']}: rnn_mode window_reset training is not implemented (replay/timing only)")
        if r["penalty_kind"] not in ("none", "cf", "sign"):
            raise ValueError(f"{r['id']}: penalty_kind must be none|cf|sign")
        if float(r["penalty_weight"]) < 0:
            raise ValueError(f"{r['id']}: penalty_weight must be >= 0")
        if r["penalty_kind"] != "none" and float(r["penalty_weight"]) > 0 and r["model"] != "mlp":
            raise ValueError(f"{r['id']}: penalty only for mlp")
    return cfg


def install():
    if _ST["installed"]:
        return
    from phantomjam.stage2 import evaluate as E2, sweep as S2, train as T2
    from phantomjam.stage3 import registry as R3
    R3.install()
    _ST["prev_hashes"], _ST["prev_load"] = T2.code_hashes, S2.load_config      # the stage3-installed versions
    T2.build_model = build_model5
    for k, v in PEN_DEFAULTS.items():
        T2.DEFAULTS.setdefault(k, v)
    T2.code_hashes = code_hashes5
    if "lstm" not in S2.MODELS:
        S2.MODELS = tuple(S2.MODELS) + ("lstm",)
    S2.load_config = load_config5
    E2.load_config = load_config5
    E2.model_from_npz = model_from_npz5
    E2.OUT = OUT
    _ST["installed"] = True
