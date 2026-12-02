"""Training loop mirroring Subhi `train_one_model` (src_main train.py), numpy only.

Per step: acc batch indices rng.integers(0, N, size=batch) then 256 rollout segments
(rng.integers(chunk), rng.integers(start) per segment), all from np.random.default_rng(seed), in that order.
The rollout segments are drawn (and discarded) even when rollout_weight == 0, so the acc batches of
`acc only` and `acc+rollout` runs with the same seed are identical.
Epoch: `steps_per_epoch` steps of Adam, then validation (full-val acc MSE + rollout on <=256 fixed segments);
selection on val_total = acc_weight*acc_val + rollout_weight*rollout_val (strict improvement), patience.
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

STAGE1_DIR = Path(__file__).resolve().parent
DEFAULTS = dict(lr=1e-3, weight_decay=0.0, batch_size=4096, grad_clip=10.0, acc_weight=1.0, rollout_weight=1.0,
                horizon=80, warmup=30, rollout_segments=256, steps_per_epoch=300, max_epochs=100, patience=10,
                dtype="float32")


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE1_DIR.glob("*.py"))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"combined": combined, "files": files}


def train_one(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, dtype=None) -> dict:
    """Returns dict(params=best params, history=list[dict], best_epoch, best_val, epochs_run, stopped_early)."""
    c = {**DEFAULTS, **cfg}
    dtype = np.dtype(dtype or c["dtype"])
    net = AccNet(c["weights"], arr.mean, arr.std, dtype)
    params = net.init_params(seed)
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
    history, stopped_early = [], False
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
            stopped_early = True
            break
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    return {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
            "epochs_run": len(history), "stopped_early": stopped_early, "net": net}


def run_dir(root: Path, config_id: str, controller: str, seed: int) -> Path:
    return Path(root) / "runs" / config_id / f"{controller}_seed{seed}"


def is_complete(d: Path) -> bool:
    return (d / "manifest.json").exists() and (d / "params.npz").exists() and (d / "history.csv").exists()


def run_and_save(entry: dict, controller: str, seed: int, arr: D.ControllerArrays, out_root: Path, pairs_sha: str,
                 log=None) -> dict:
    d = run_dir(out_root, entry["id"], controller, seed)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = train_one(arr, entry, seed, log=log)
    wall = time.time() - t0
    p = res["params"]
    np.savez(d / "params.npz", **p, input_mean=arr.mean, input_std=arr.std, variant=np.array(entry["weights"]),
             best_epoch=np.array(res["best_epoch"]))
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {"config_id": entry["id"], "controller": controller, "seed": seed, "config": {**DEFAULTS, **entry},
           "code_sha256": code_hashes(), "pairs_parquet_sha256": pairs_sha, "wall_time_s": wall,
           "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"], "best_val_loss": res["best_val"],
           "stopped_early": res["stopped_early"], "numpy_version": np.__version__,
           "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS")},
           "n_params": int(sum(v.size for v in p.values())), "dtype": str(res["net"].dtype)}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")                    # manifest last = completeness marker
    return man
