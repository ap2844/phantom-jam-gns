"""Stage 4 trainer: stage1 MLP trainer + differentiable event (amplification) loss.

total gradient per step = aw*d acc + rw*d rollout + [every `event_every`-th step] lambda_D*event_every*d event_loss
(the factor event_every makes the expected per-step contribution lambda_D). Event loss uses all training events of
the controller (event_batch = 0) or a random subset of `event_batch` events drawn from a SEPARATE rng stream, so the
acc/rollout rng stream is identical to stage1 and lambda_D = 0 reproduces stage1.train_one bit for bit.
Extra config keys: lambda_D (0), event_every (10), event_batch (0=all), tau (0.05 m/s), event_floor (1e-3),
selection ("val_total" | "val_total+event": val_total + lambda_D * val event loss when val events exist).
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
from phantomjam.stage1 import train as T1
from phantomjam.stage1.losses import acc_loss, rollout_loss, validation_losses
from phantomjam.stage1.nets import AccNet
from phantomjam.stage1.optim import Adam, clip_grad_norm
from phantomjam.stage4 import event_loss as EL

STAGE4_DIR = Path(__file__).resolve().parent
DEFAULTS = {**T1.DEFAULTS, "weights": "unconstrained", "lambda_D": 0.0, "event_every": 10, "event_batch": 0,
            "tau": 0.05, "event_floor": 1e-3, "selection": "val_total"}
run_dir, is_complete = T1.run_dir, T1.is_complete


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE4_DIR.glob("*.py"))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"combined": combined, "files": files, "stage1": T1.code_hashes()}


def train_one(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, dtype=None,
              events: EL.EventBatch | None = None, val_events: EL.EventBatch | None = None) -> dict:
    """events / val_events: EventBatch of the controller's TRAIN / VAL events (None or empty = none)."""
    c = {**DEFAULTS, **cfg}
    if c["selection"] not in ("val_total", "val_total+event"):
        raise ValueError(f"unknown selection {c['selection']}")
    dtype = np.dtype(dtype or c["dtype"])
    net = AccNet(c["weights"], arr.mean, arr.std, dtype)
    params = net.init_params(seed)
    opt = Adam(params, lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    H, W = int(c["horizon"]), int(c["warmup"])
    seg_len = H + 1
    bs, spe = int(c["batch_size"]), int(c["steps_per_epoch"])
    aw, rw, clip = float(c["acc_weight"]), float(c["rollout_weight"]), float(c["grad_clip"])
    nseg = int(c["rollout_segments"])
    lam, every, ebatch = float(c["lambda_D"]), int(c["event_every"]), int(c["event_batch"])
    tau, floor = float(c["tau"]), float(c["event_floor"])
    has_ev = events is not None and len(events) > 0
    has_val_ev = val_events is not None and len(val_events) > 0
    ev_active = lam != 0.0 and has_ev
    if lam != 0.0 and not has_ev and log:
        log(f"{arr.name}: no training events -> event loss OFF (lambda_D={lam} ignored)")
    chunks = arr.train_chunks(seg_len)
    seg_v = np.ascontiguousarray(arr.val_segments(seg_len, nseg), dtype=dtype)
    Xtr, ytr = arr.Xtr.astype(dtype, copy=False), arr.ytr.astype(dtype, copy=False)
    Xv, yv = arr.Xv.astype(dtype, copy=False), arr.yv.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    erng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xD1]))
    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped_early = [], False
    gstep = 0
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.perf_counter()
        ea, er, et, ee = [], [], [], []
        n_clamped = 0
        for _ in range(spe):
            eff = net.effective(params)
            geff = net.zeros_like_params()
            idx = rng.integers(0, len(Xtr), size=bs)
            acc = acc_loss(net, eff, Xtr[idx], ytr[idx], geff, scale=aw)
            seg = D.sample_segments(chunks, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = rollout_loss(net, eff, seg, arr.std, D.DT, H, W, geff, scale=rw)
            if ev_active and gstep % every == 0:
                sub = events
                if 0 < ebatch < len(events):
                    sub = events.subset(np.sort(erng.choice(len(events), size=ebatch, replace=False)))
                r = EL.event_loss(net, eff, sub, tau, geff, scale=lam * every, floor=floor)
                ee.append(r["loss"])
                n_clamped += r["n_clamped"]
            gstep += 1
            grads = net.param_grads(params, geff)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            ea.append(acc)
            er.append(roll)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = net.effective(params)
        acc_v, roll_v = validation_losses(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        total_v = aw * acc_v + rw * roll_v
        ev_val = ev_tr = float("nan")
        nclamp_val = 0
        if has_val_ev:
            r = EL.event_loss(net, eff, val_events, tau, None, floor=floor)
            ev_val, nclamp_val = r["loss"], r["n_clamped"]
        if has_ev:
            r = EL.event_loss(net, eff, events, tau, None, floor=floor)
            ev_tr = r["loss"]
        sel = total_v + (lam * ev_val if (c["selection"] == "val_total+event" and has_val_ev) else 0.0)
        row = {"epoch": epoch, "train_acc": float(np.mean(ea)), "train_rollout": float(np.mean(er)),
               "train_total": float(np.mean(et)), "val_acc": acc_v, "val_rollout": roll_v, "val_total": total_v,
               "train_event_step": float(np.mean(ee)) if ee else float("nan"), "train_event_full": ev_tr,
               "val_event": ev_val, "val_event_clamped": nclamp_val, "train_event_clamped_steps": n_clamped,
               "selection_value": sel, "seconds": time.perf_counter() - t0}
        history.append(row)
        if log:
            log(f"{arr.name} seed {seed} epoch {epoch:03d}/{c['max_epochs']} train={row['train_total']:.5f} "
                f"val={total_v:.5f} acc_val={acc_v:.5f} roll_val={roll_v:.5f} ev_train={ev_tr:.4f} ev_val={ev_val:.4f} "
                f"sel={sel:.5f} ({row['seconds']:.1f}s)")
        if sel < best_val:
            best_val, best_params, best_epoch, since = sel, copy.deepcopy(params), epoch, 0
        else:
            since += 1
        if since >= int(c["patience"]):
            stopped_early = True
            break
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    return {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
            "epochs_run": len(history), "stopped_early": stopped_early, "net": net,
            "event_loss_active": bool(ev_active), "n_train_events": int(len(events)) if has_ev else 0,
            "n_val_events": int(len(val_events)) if has_val_ev else 0}


def save_run(d: Path, entry: dict, controller: str, seed: int, arr: D.ControllerArrays, res: dict, wall: float,
             pairs_sha: str, extra: dict | None = None) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    p = res["params"]
    np.savez(d / "params.npz", **p, input_mean=arr.mean, input_std=arr.std, variant=np.array(entry["weights"]),
             best_epoch=np.array(res["best_epoch"]))
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {"config_id": entry["id"], "controller": controller, "seed": seed, "config": {**DEFAULTS, **entry},
           "code_sha256": code_hashes(), "pairs_parquet_sha256": pairs_sha, "wall_time_s": wall,
           "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"], "best_selection_value": res["best_val"],
           "best_val_loss": float(res["history"][res["best_epoch"] - 1]["val_total"]),
           "stopped_early": res["stopped_early"], "numpy_version": np.__version__,
           "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS")},
           "n_params": int(sum(v.size for v in p.values())), "dtype": str(res["net"].dtype),
           "event_loss_active": res["event_loss_active"], "n_train_event_pairs": res["n_train_events"],
           "n_val_event_pairs": res["n_val_events"], "n_train_rows": int(len(arr.Xtr)), "n_val_rows": int(len(arr.Xv)),
           **(extra or {})}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")                    # manifest last = completeness marker
    return man


def run_and_save(entry: dict, controller: str, seed: int, arr: D.ControllerArrays, out_root: Path, pairs_sha: str,
                 events=None, val_events=None, log=None) -> dict:
    d = run_dir(out_root, entry["id"], controller, seed)
    t0 = time.time()
    res = train_one(arr, entry, seed, log=log, events=events, val_events=val_events)
    return save_run(d, entry, controller, seed, arr, res, time.time() - t0, pairs_sha)
