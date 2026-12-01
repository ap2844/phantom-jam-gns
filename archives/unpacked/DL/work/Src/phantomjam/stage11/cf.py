"""cf-stability-penalised nets: (a) cf-V-ft = V-ft protocol with the cf "jacobian" penalty kept, (b) fold-trained cf-MLP-jac parents.

(a) `train_cf_ft` is stage6.train_mlp (acc + rollout, Adam, clip, selection on the vehicle-filtered val_total, parent epoch 0 a
candidate) plus, at every step, the stage-5 cf penalty (weight, margin, 16 equilibrium speeds ~ U[5,30], detached equilibria)
accumulated into the same gradient before clipping. The penalty speeds come from a SEPARATE rng stream, so the batch / segment
draws are identical to V-ft with the same slot seed (protocol: <=30 epochs, patience 5, lr 3e-4, same slot seeds).
(b) `fit_cfjac_fold`: the stage-5 cf-MLP-jac trainer (stage2.train_one with the stage-5 registry installed, bit-identical to the
full-data stage-5 fits when given the same arrays) on a CV fold's training data -> fold parents of cf-V-ft in CV.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from phantomjam.stage1 import data as D
from phantomjam.stage1.losses import acc_loss, rollout_loss, validation_losses
from phantomjam.stage1.nets import AccNet
from phantomjam.stage1.optim import Adam, clip_grad_norm
from phantomjam.stage5 import penalty as P5
from phantomjam.stage6.train import DEFAULTS as S6_DEFAULTS
from phantomjam.stage10 import train as T10

CF_PEN = {"penalty_weight": 1.0, "penalty_margin": 0.5, "penalty_n_eq": 16, "penalty_vmin": 5.0, "penalty_vmax": 30.0}
DEFAULTS = {**S6_DEFAULTS, **CF_PEN}


def cf_penalty_step(net, eff, geff, speeds, c) -> float:
    """Accumulate weight * d(cf penalty)/d(params) at the detached equilibria of `speeds` into geff; returns the value."""
    s, found = P5.find_equilibria(net, eff, speeds)
    X = np.stack([s, np.zeros_like(s), np.asarray(speeds, net.dtype)], axis=1)
    return P5.penalty(net, eff, X, "cf", float(c["penalty_margin"]), found, float(c["penalty_weight"]), geff)


def train_cf_ft(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, init_params: dict | None = None,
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
    nseg, pw = int(c["rollout_segments"]), float(c["penalty_weight"])
    vlo, vhi, neq = float(c["penalty_vmin"]), float(c["penalty_vmax"]), int(c["penalty_n_eq"])
    chunks = arr.train_chunks(seg_len)
    seg_v = np.ascontiguousarray(arr.val_segments(seg_len, nseg), dtype=dtype)
    Xtr, ytr = arr.Xtr.astype(dtype, copy=False), arr.ytr.astype(dtype, copy=False)
    Xv, yv = arr.Xv.astype(dtype, copy=False), arr.yv.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xCF11]))
    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped = [], False
    if include_init:
        eff = net.effective(params)
        a0, r0 = validation_losses(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        best_val, best_params = aw * a0 + rw * r0, copy.deepcopy(params)
        history.append({"epoch": 0, "train_acc": np.nan, "train_rollout": np.nan, "train_total": np.nan, "val_acc": a0,
                        "val_rollout": r0, "val_total": best_val, "train_penalty": np.nan, "seconds": 0.0})
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.perf_counter()
        ea, er, et, ep = [], [], [], []
        for _ in range(spe):
            eff = net.effective(params)
            geff = net.zeros_like_params()
            idx = rng.integers(0, len(Xtr), size=bs)
            acc = acc_loss(net, eff, Xtr[idx], ytr[idx], geff, scale=aw)
            pen = float("nan")
            if pw != 0.0:
                speeds = vlo + (vhi - vlo) * prng.random(neq)
                pen = cf_penalty_step(net, eff, geff, speeds, c)
            seg = D.sample_segments(chunks, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = rollout_loss(net, eff, seg, arr.std, D.DT, H, W, geff, scale=rw)
            grads = net.param_grads(params, geff)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            ea.append(acc)
            er.append(roll)
            ep.append(pen)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = net.effective(params)
        acc_v, roll_v = validation_losses(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        total_v = aw * acc_v + rw * roll_v                         # selection on the unchanged val_total (as stage 5 / V-ft)
        row = {"epoch": epoch, "train_acc": float(np.mean(ea)), "train_rollout": float(np.mean(er)),
               "train_total": float(np.mean(et)), "val_acc": acc_v, "val_rollout": roll_v, "val_total": total_v,
               "train_penalty": float(np.nanmean(ep)) if pw != 0.0 else float("nan"), "seconds": time.perf_counter() - t0}
        history.append(row)
        if log:
            log(f"{arr.name} seed {seed} epoch {epoch:03d}/{c['max_epochs']} train={row['train_total']:.5f} "
                f"val={total_v:.5f} pen={row['train_penalty']:.4f} ({row['seconds']:.1f}s)")
        if total_v < best_val:
            best_val, best_params, best_epoch, since = total_v, copy.deepcopy(params), epoch, 0
        else:
            since += 1
        if since >= int(c["patience"]):
            stopped = True
            break
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    return {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
            "epochs_run": len([h for h in history if h["epoch"] > 0]), "stopped_early": stopped, "net": net}


def fit_cfvft_slot(entry: dict, controller: str, key, seed: int, arr_type: D.ControllerArrays, *, pdir, log=None):
    """One (type, follower vehicle) slot of cf-V-ft: fine-tune the cf-MLP-jac parent. Returns (res, arr_used, extra).
    Slot without usable rollout data -> the parent itself (manifest fallback_parent=true), as stage-10 V-ft variants."""
    cfg = {**DEFAULTS, **entry}
    params, pm, ps, pact = T10.load_parent(pdir)
    if not (np.allclose(pm, arr_type.mean, rtol=1e-6, atol=1e-6) and np.allclose(ps, arr_type.std, rtol=1e-6, atol=1e-6)):
        raise ValueError(f"parent normalisation {pdir} differs from the data's type-level mean/std")
    extra = {"parent_dir": str(pdir)}
    seed_slot = T10.slot_seed(seed, "follower", key)
    try:
        a = T10.slot_arrays(arr_type, key)
    except T10.SlotThin as exc:
        net = AccNet("unconstrained", arr_type.mean, arr_type.std, np.float32)
        res = {"params": {k: np.array(v) for k, v in params.items()}, "history": [{"epoch": 0, "val_total": float("nan")}],
               "best_epoch": 0, "best_val": float("nan"), "epochs_run": 0, "stopped_early": False, "net": net}
        return res, arr_type, {**extra, "fallback_parent": True, "fallback_reason": str(exc)}
    a.mean, a.std = pm, ps
    res = train_cf_ft(a, cfg, seed_slot, log=log, init_params=params, include_init=bool(entry.get("include_parent", True)))
    return res, a, {**extra, "slot_seed": seed_slot, "fallback_parent": False}


def fit_cfjac_fold(entry: dict, seed: int, arr: D.ControllerArrays, log=None) -> dict:
    """Stage-5 cf-MLP-jac trainer on (fold) arrays: stage2.train_one with the stage-5 registry."""
    from phantomjam.stage2 import train as T2
    from phantomjam.stage5 import registry
    registry.install()
    cfg = {**T2.DEFAULTS, **entry}
    return T2.train_one(arr, cfg, int(seed), log=log)
