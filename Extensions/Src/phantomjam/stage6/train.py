"""Stage 6 trainers (numpy). Same loop as stage1 `train_one` (acc + rollout, Adam, clip, val_total selection, patience).

  train_mlp   3->64->64->1 net on any ControllerArrays (V-roll slot; V-ft slot when `init_params` is given).
              With init_params=None, vehicle-less arrays and the stage1 seed it is bit-identical to stage1.train_one.
  train_emb   V-emb: one net per controller type with a one-hot vehicle input, trained on all of the type's rows.

Per-slot seeds: slot_seed(seed, vehicle_index) = seed + 1000*(vehicle_index+1) (independent init / batch streams across
the four vehicle nets of a (type, seed)); V-emb and the stage-1 parent use the plain seed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from phantomjam.stage1 import data as D
from phantomjam.stage1.losses import acc_loss, rollout_loss, validation_losses
from phantomjam.stage1.nets import AccNet
from phantomjam.stage1.optim import Adam, clip_grad_norm
from phantomjam.stage1.train import DEFAULTS as S1_DEFAULTS
from phantomjam.stage6 import emb as E
from phantomjam.stage6.common import VEHICLES, VEH_SHORT, fixed_segments_v, sample_segments_v, vehicle_chunks, vehicle_ids

STAGE6_DIR = Path(__file__).resolve().parent
DEFAULTS = {**S1_DEFAULTS, "weights": "unconstrained", "model": "v-roll", "parent": "U-roll", "include_parent": True}


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE6_DIR.glob("*.py"))}
    return {"combined": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def slot_seed(seed: int, vehicle_index: int) -> int:
    return int(seed) + 1000 * (int(vehicle_index) + 1)


def _finish(best_params, history, best_epoch, best_val, stopped, net):
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    return {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
            "epochs_run": len([h for h in history if h["epoch"] > 0]), "stopped_early": stopped, "net": net}


def train_mlp(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, init_params: dict | None = None,
              include_init: bool = False, dtype=None) -> dict:
    c = {**DEFAULTS, **cfg}
    dtype = np.dtype(dtype or c["dtype"])
    net = AccNet(c["weights"], arr.mean, arr.std, dtype)
    params = net.init_params(seed) if init_params is None else {k: np.array(v, dtype=dtype) for k, v in init_params.items()}
    opt = Adam(params, lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    H, W = int(c["horizon"]), int(c["warmup"])
    seg_len = H + 1
    bs, spe = int(c["batch_size"]), int(c["steps_per_epoch"])
    aw, rw, clip = float(c["acc_weight"]), float(c["rollout_weight"]), float(c["grad_clip"])
    nseg = int(c["rollout_segments"])
    chunks = arr.train_chunks(seg_len)
    seg_v = np.ascontiguousarray(arr.val_segments(seg_len, nseg), dtype=dtype)
    Xtr, ytr = arr.Xtr.astype(dtype, copy=False), arr.ytr.astype(dtype, copy=False)
    Xv, yv = arr.Xv.astype(dtype, copy=False), arr.yv.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped = [], False
    if include_init:
        eff = net.effective(params)
        a0, r0 = validation_losses(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        best_val, best_params = aw * a0 + rw * r0, copy.deepcopy(params)
        history.append({"epoch": 0, "train_acc": np.nan, "train_rollout": np.nan, "train_total": np.nan, "val_acc": a0,
                        "val_rollout": r0, "val_total": best_val, "seconds": 0.0})
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.perf_counter()
        ea, er, et = [], [], []
        for _ in range(spe):
            eff = net.effective(params)
            geff = net.zeros_like_params()
            idx = rng.integers(0, len(Xtr), size=bs)
            acc = acc_loss(net, eff, Xtr[idx], ytr[idx], geff, scale=aw)
            seg = D.sample_segments(chunks, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = rollout_loss(net, eff, seg, arr.std, D.DT, H, W, geff, scale=rw)
            grads = net.param_grads(params, geff)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            ea.append(acc)
            er.append(roll)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = net.effective(params)
        acc_v, roll_v = validation_losses(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        total_v = aw * acc_v + rw * roll_v
        row = {"epoch": epoch, "train_acc": float(np.mean(ea)), "train_rollout": float(np.mean(er)),
               "train_total": float(np.mean(et)), "val_acc": acc_v, "val_rollout": roll_v, "val_total": total_v,
               "seconds": time.perf_counter() - t0}
        history.append(row)
        if log:
            log(f"{arr.name} seed {seed} epoch {epoch:03d}/{c['max_epochs']} train={row['train_total']:.5f} "
                f"val={total_v:.5f} acc_val={acc_v:.5f} roll_val={roll_v:.5f} ({row['seconds']:.1f}s)")
        if total_v < best_val:
            best_val, best_params, best_epoch, since = total_v, copy.deepcopy(params), epoch, 0
        else:
            since += 1
        if since >= int(c["patience"]):
            stopped = True
            break
    return _finish(best_params, history, best_epoch, best_val, stopped, net)


def emb_inputs(arr: D.ControllerArrays, seg_len: int, nseg: int):
    """(train chunks, chunk vehicles, val segments (4,L,m), val segment vehicles, train row veh, val row veh)."""
    ch, chv = vehicle_chunks(arr.train_frame, seg_len)
    vch, vchv = vehicle_chunks(arr.val_frame, seg_len)
    vs, vsv = fixed_segments_v(vch, vchv, seg_len, nseg)
    return ch, chv, D.to_layout(vs), vsv, vehicle_ids(arr.train_frame), vehicle_ids(arr.val_frame)


def train_emb(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, dtype=None) -> dict:
    c = {**DEFAULTS, **cfg}
    dtype = np.dtype(dtype or c["dtype"])
    net = E.EmbNet(arr.mean, arr.std, dtype)
    params = net.init_params(seed)
    opt = Adam(params, lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    H, W = int(c["horizon"]), int(c["warmup"])
    seg_len = H + 1
    bs, spe = int(c["batch_size"]), int(c["steps_per_epoch"])
    aw, rw, clip = float(c["acc_weight"]), float(c["rollout_weight"]), float(c["grad_clip"])
    nseg = int(c["rollout_segments"])
    chunks, chv, seg_v, seg_vv, vtr, vva = emb_inputs(arr, seg_len, nseg)
    seg_v = np.ascontiguousarray(seg_v, dtype=dtype)
    Xtr, ytr = arr.Xtr.astype(dtype, copy=False), arr.ytr.astype(dtype, copy=False)
    Xv, yv = arr.Xv.astype(dtype, copy=False), arr.yv.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped = [], False
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.perf_counter()
        ea, er, et = [], [], []
        for _ in range(spe):
            eff = net.effective(params)
            geff = net.zeros_like_params()
            idx = rng.integers(0, len(Xtr), size=bs)
            acc = E.acc_loss(net, eff, Xtr[idx], vtr[idx], ytr[idx], geff, scale=aw)
            seg, sv = sample_segments_v(chunks, chv, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = E.rollout_loss(net, eff, seg, sv, arr.std, D.DT, H, W, geff, scale=rw)
            grads = net.param_grads(params, geff)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            ea.append(acc)
            er.append(roll)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = net.effective(params)
        acc_v, roll_v = E.validation_losses(net, eff, Xv, vva, yv, seg_v, seg_vv, arr.std, D.DT, H, W)
        total_v = aw * acc_v + rw * roll_v
        row = {"epoch": epoch, "train_acc": float(np.mean(ea)), "train_rollout": float(np.mean(er)),
               "train_total": float(np.mean(et)), "val_acc": acc_v, "val_rollout": roll_v, "val_total": total_v,
               "seconds": time.perf_counter() - t0}
        history.append(row)
        if log:
            log(f"{arr.name} seed {seed} epoch {epoch:03d}/{c['max_epochs']} train={row['train_total']:.5f} "
                f"val={total_v:.5f} acc_val={acc_v:.5f} roll_val={roll_v:.5f} ({row['seconds']:.1f}s)")
        if total_v < best_val:
            best_val, best_params, best_epoch, since = total_v, copy.deepcopy(params), epoch, 0
        else:
            since += 1
        if since >= int(c["patience"]):
            stopped = True
            break
    return _finish(best_params, history, best_epoch, best_val, stopped, net)


# ------------------------------------------------------------------ parent (V-ft)
def load_parent(d: Path, dtype=np.float32):
    """Read-only load of a stage-1 style run dir -> (params, input_mean, input_std)."""
    z = np.load(Path(d) / "params.npz")
    if str(z["variant"]) != "unconstrained":
        raise ValueError(f"parent {d} is not an unconstrained net")
    return ({k: np.array(z[k], dtype=dtype) for k in ("W1", "b1", "W2", "b2", "W3", "b3")},
            np.array(z["input_mean"]), np.array(z["input_std"]))


# ------------------------------------------------------------------ run dirs / saving
def slot_name(controller: str, vehicle: str | None, seed: int) -> str:
    return f"{controller}_seed{seed}" if vehicle is None else f"{controller}_{VEH_SHORT[vehicle]}_seed{seed}"


def run_dir(root: Path, config_id: str, name: str) -> Path:
    return Path(root) / "runs" / config_id / name


def is_complete(d: Path) -> bool:
    return (d / "manifest.json").exists() and (d / "params.npz").exists() and (d / "history.csv").exists()


def save_run(d: Path, entry: dict, controller: str, vehicle: str | None, seed: int, arr: D.ControllerArrays, res: dict,
             wall: float, pairs_sha: str, extra: dict | None = None) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    p = res["params"]
    np.savez(d / "params.npz", **p, input_mean=arr.mean, input_std=arr.std,
             variant=np.array("emb" if res["net"].variant == "emb" else entry["weights"]),
             best_epoch=np.array(res["best_epoch"]))
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {"config_id": entry["id"], "controller": controller, "vehicle": vehicle, "seed": seed,
           "config": {**DEFAULTS, **entry}, "code_sha256": code_hashes(), "pairs_parquet_sha256": pairs_sha,
           "wall_time_s": wall, "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"],
           "best_val_loss": res["best_val"], "stopped_early": res["stopped_early"], "numpy_version": np.__version__,
           "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "n_params": int(sum(v.size for v in p.values())), "dtype": str(res["net"].dtype),
           "train_rows": int(len(arr.Xtr)), "val_rows": int(len(arr.Xv)), **(extra or {})}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")                       # manifest last = completeness marker
    return man


def fit_slot(entry: dict, controller: str, vehicle: str | None, seed: int, arr_type: D.ControllerArrays, *,
             parent_dir: Path | None = None, log=None) -> tuple:
    """Train one task of a config on type-level ControllerArrays (full-data or a CV fold).

    v-roll / v-ft: one net for (controller, vehicle) ; v-emb: one net for the controller (vehicle None).
    Returns (res, arr_used, extra_manifest)."""
    from phantomjam.stage6.common import vehicle_arrays
    model = entry["model"]
    if model == "v-emb":
        return train_emb(arr_type, entry, seed, log=log), arr_type, {}
    vi = VEHICLES.index(vehicle)
    if model == "v-roll":
        a = vehicle_arrays(arr_type, vehicle, "vehicle")
        return train_mlp(a, entry, slot_seed(seed, vi), log=log), a, {"slot_seed": slot_seed(seed, vi)}
    if model == "v-ft":
        params, pm, ps = load_parent(parent_dir)
        if not (np.allclose(pm, arr_type.mean, rtol=1e-6, atol=1e-6) and np.allclose(ps, arr_type.std, rtol=1e-6, atol=1e-6)):
            raise ValueError(f"parent normalisation {parent_dir} differs from the data's type-level mean/std")
        a = vehicle_arrays(arr_type, vehicle, "type")
        a.mean, a.std = pm, ps                               # keep the parent's own type-level normalisation exactly
        res = train_mlp(a, entry, slot_seed(seed, vi), log=log, init_params=params,
                        include_init=bool(entry.get("include_parent", True)))
        return res, a, {"slot_seed": slot_seed(seed, vi), "parent_dir": str(parent_dir)}
    raise ValueError(f"unknown model {model}")
