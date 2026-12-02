"""Stage 2 training loop (mirrors stage1.train.train_one; the `mlp` path is bit-identical to Stage 1).

Config keys on top of Stage 1: model = "mlp"|"lag"|"history", history_len (L, default 10), hidden (36),
tau0 (0.3 s), lag_init ("prev"|"first"), plus the Stage-1 keys (weights, rollout_weight, horizon, warmup, ...).

Segment sampling: seg_len = model.prehist + horizon + 1 recorded samples. The rollout starts at sample index
`prehist` of the segment; the `prehist` samples before it are RECORDED history (history model: L-1 samples;
lag model, lag_init="prev": 1 sample, only its recorded `a` is used). Acc-loss rows must have `min_run`
contiguous recorded predecessors in the same chunk (lag 1, history L-1); `mlp` uses all rows (as Stage 1).
Validation acc MSE is over all validation rows with a valid predecessor (all rows for mlp); rollout validation
over <=256 fixed segments (with their prehistory). RNG order per step: acc indices, then rollout segments.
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

from phantomjam.stage1 import data as D1
from phantomjam.stage1 import train as T1
from phantomjam.stage1.optim import Adam, clip_grad_norm
from phantomjam.stage2 import data as D2
from phantomjam.stage2.nets import build_model

STAGE2_DIR = Path(__file__).resolve().parent
DEFAULTS = {**T1.DEFAULTS, "model": "mlp", "weights": "unconstrained", "history_len": 10, "hidden": 36,
            "tau0": 0.3, "lag_init": "prev", "lag_acc_mode": "teacher"}
run_dir, is_complete = T1.run_dir, T1.is_complete


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE2_DIR.glob("*.py"))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"combined": combined, "files": files, "stage1": T1.code_hashes()}


def val_losses(model, eff, prep, seg_v, horizon, warmup, dt=D2.DT):
    """(acc_val, rollout_val). acc over all valid validation rows in 8192-row blocks."""
    idx = np.arange(len(prep.X["val"])) if model.min_run == 0 else prep.valid_idx("val", model.min_run)
    preds = [model.predict(eff, model.acc_batch(prep, "val", idx[s:s + 8192])) for s in range(0, len(idx), 8192)]
    pred = np.concatenate(preds)
    acc = float(np.mean((pred - prep.y["val"][idx]) ** 2, dtype=model.dtype))
    return acc, model.rollout_loss(eff, seg_v, dt, horizon, warmup)


def train_one(arr: D1.ControllerArrays, cfg: dict, seed: int, log=None, dtype=None) -> dict:
    c = {**DEFAULTS, **cfg}
    dtype = np.dtype(dtype or c["dtype"])
    model = build_model(c, arr.mean, arr.std, dtype)
    params = model.init_params(seed)
    opt = Adam(params, lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    H, W = int(c["horizon"]), int(c["warmup"])
    seg_len = model.prehist + H + 1
    bs, spe = int(c["batch_size"]), int(c["steps_per_epoch"])
    aw, rw, clip = float(c["acc_weight"]), float(c["rollout_weight"]), float(c["grad_clip"])
    nseg = int(c["rollout_segments"])
    prep = D2.Prepared(arr, dtype)
    chunks = prep.chunks(seg_len)
    seg_v = prep.val_segments(seg_len, nseg)
    rng = np.random.default_rng(seed)
    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped_early = [], False
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.perf_counter()
        ea, er, et = [], [], []
        for _ in range(spe):
            eff = model.effective(params)
            geff = model.zeros_like_params()
            idx = model.draw_idx(prep, rng, bs)
            acc = model.acc_loss(eff, model.acc_batch(prep, "train", idx), geff, scale=aw)
            seg = D2.sample_segments(chunks, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = model.rollout_loss(eff, seg, D1.DT, H, W, geff, scale=rw)
            grads = model.param_grads(params, geff)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            ea.append(acc)
            er.append(roll)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = model.effective(params)
        acc_v, roll_v = val_losses(model, eff, prep, seg_v, H, W)
        total_v = aw * acc_v + rw * roll_v
        row = {"epoch": epoch, "train_acc": float(np.mean(ea)), "train_rollout": float(np.mean(er)),
               "train_total": float(np.mean(et)), "val_acc": acc_v, "val_rollout": roll_v, "val_total": total_v,
               "seconds": time.perf_counter() - t0}
        if "rho" in params:
            row["gamma"] = float(model.effective(params)["gamma"])
        history.append(row)
        if log:
            g = f" gamma={row['gamma']:.4f}" if "gamma" in row else ""
            log(f"{arr.name} seed {seed} epoch {epoch:03d}/{c['max_epochs']} train={row['train_total']:.5f} "
                f"val={total_v:.5f} acc_val={acc_v:.5f} roll_val={roll_v:.5f}{g} ({row['seconds']:.1f}s)")
        if total_v < best_val:
            best_val, best_params, best_epoch, since = total_v, copy.deepcopy(params), epoch, 0
        else:
            since += 1
        if since >= int(c["patience"]):
            stopped_early = True
            break
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    return {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
            "epochs_run": len(history), "stopped_early": stopped_early, "net": model, "model": model}


def run_and_save(entry: dict, controller: str, seed: int, arr: D1.ControllerArrays, out_root: Path, pairs_sha: str,
                 log=None) -> dict:
    d = run_dir(out_root, entry["id"], controller, seed)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = train_one(arr, entry, seed, log=log)
    wall = time.time() - t0
    p, model = res["params"], res["model"]
    c = {**DEFAULTS, **entry}
    np.savez(d / "params.npz", **p, input_mean=arr.mean, input_std=arr.std, variant=np.array(model.variant),
             best_epoch=np.array(res["best_epoch"]), model=np.array(model.kind),
             history_len=np.array(c["history_len"]), hidden=np.array(c["hidden"]), tau0=np.array(float(c["tau0"])),
             lag_init=np.array(c["lag_init"]), lag_acc_mode=np.array(c["lag_acc_mode"]))
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {"config_id": entry["id"], "controller": controller, "seed": seed, "config": c,
           "code_sha256": code_hashes(), "pairs_parquet_sha256": pairs_sha, "wall_time_s": wall,
           "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"], "best_val_loss": res["best_val"],
           "stopped_early": res["stopped_early"], "numpy_version": np.__version__,
           "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS")},
           "n_params": int(sum(v.size for v in p.values())), "dtype": str(model.dtype), "model_meta": model.meta()}
    if "rho" in p:
        man["final_gamma"] = float(model.effective(p)["gamma"])
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")
    return man

