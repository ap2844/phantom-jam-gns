"""Stage-10 trainer: stage6 `train_mlp` + optional (all default OFF) new terms. OFF path == stage6.train_mlp, bit for bit.

Options (cfg keys; defaults = off):
  act          "tanh" | "softplus" | "silu"   hidden activation (non-tanh -> GNet path)
  out_c,out_r  bounded output a = c + r tanh(g)                       (GNet path)
  pull_lambda  L2 pull lam*sum||theta-theta_parent||^2 to the init params (A3)
  noise_arm    "" | "clean" | "plain" | "corrected" | "sham" | "partial"  input-noise arm (D1/D3); noise_eta (x speed SD),
               noise_alpha (partial correction strength). Noise: follower speed v~ = v + d, dv~ = dv - d (acc batch only);
               targets: plain y, corrected y - d/dt, partial y - alpha d/dt, sham y - d'/dt with d' independent, same variance.
               Own RNG stream -> the batch / segment draws are identical across arms.
  lik          AR(1) Gaussian likelihood replaces the acc MSE (C2); rho/sigma learned, loss scaled by sigma0^2 (= parent
               residual variance) so that at rho=0, sigma=sigma0 it has the same gradient scale as the MSE.
  fixed_budget no early stopping (patience >= max_epochs); the result also carries `final_params`.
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
from phantomjam.stage1.nets import AccNet, BoundNet, KEYS
from phantomjam.stage1.optim import Adam, clip_grad_norm
from phantomjam.stage6.train import DEFAULTS as S6_DEFAULTS
from phantomjam.stage10 import gnet as G

STAGE10_DIR = Path(__file__).resolve().parent
DEFAULTS = {**S6_DEFAULTS, "act": "tanh", "out_c": None, "out_r": None, "pull_lambda": 0.0, "noise_arm": "",
            "noise_eta": 0.05, "noise_alpha": 1.0, "lik": False, "lik_window": 41, "lik_windows_per_step": 128,
            "fixed_budget": False}
NOISE_ARMS = ("", "clean", "plain", "corrected", "sham", "partial")


def code_hashes() -> dict:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE10_DIR.glob("*.py"))}
    return {"combined": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def is_plain(c: dict) -> bool:
    return c["act"] == "tanh" and c["out_c"] is None


# ------------------------------------------------------------------ AR(1) windows
def ar_chunks(frame: pd.DataFrame, win: int, dt: float = D.DT) -> list:
    """Contiguous chunks (>= win samples) as float32 arrays (len, 4) = [gap, dv, v, a]."""
    out = []
    for _, g in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        g = g.sort_values("t")
        if len(g) < win:
            continue
        if not np.allclose(np.diff(g["t"].to_numpy(dtype=np.float32)), dt, atol=0.02):
            continue
        out.append(g[["gap", "dv", "v", "a"]].to_numpy(dtype=np.float32))
    return out


def fixed_windows(chunks: list, win: int, count: int = 256) -> np.ndarray:
    cand = []
    for ch in chunks:
        last = len(ch) - win
        for st in np.linspace(0, last, num=min(4, last + 1), dtype=int):
            cand.append(ch[st:st + win])
    if not cand:
        raise ValueError("no AR(1) validation windows")
    if len(cand) > count:
        cand = [cand[i] for i in np.linspace(0, len(cand) - 1, count, dtype=int)]
    return np.stack(cand)


def sample_windows(chunks: list, count: int, rng, win: int) -> np.ndarray:
    out = np.empty((count, win, 4), np.float32)
    for i in range(count):
        ch = chunks[rng.integers(0, len(chunks))]
        st = rng.integers(0, len(ch) - win + 1)
        out[i] = ch[st:st + win]
    return out


def noise_batch(arm: str, Xb, yb, sd_v: float, eta: float, alpha: float, nrng, dt: float = D.DT):
    """(X~, y~) for one accuracy batch. X columns gap, dv, v."""
    if arm in ("", "clean"):
        return Xb, yb
    delta = (eta * sd_v * nrng.standard_normal(len(Xb))).astype(Xb.dtype)
    X = Xb.copy()
    X[:, 2] += delta
    X[:, 1] -= delta
    if arm == "plain":
        return X, yb
    if arm == "corrected":
        return X, yb - delta / Xb.dtype.type(dt)
    if arm == "partial":
        return X, yb - Xb.dtype.type(alpha) * delta / Xb.dtype.type(dt)
    if arm == "sham":
        d2 = (eta * sd_v * nrng.standard_normal(len(Xb))).astype(Xb.dtype)
        return X, yb - d2 / Xb.dtype.type(dt)
    raise ValueError(arm)


# ------------------------------------------------------------------ trainer
def train_g(arr: D.ControllerArrays, cfg: dict, seed: int, log=None, init_params: dict | None = None,
            include_init: bool = False, dtype=None) -> dict:
    c = {**DEFAULTS, **cfg}
    dtype = np.dtype(dtype or c["dtype"])
    plain = is_plain(c)
    net = (AccNet(c["weights"], arr.mean, arr.std, dtype) if plain else
           G.GNet(arr.mean, arr.std, dtype, c["act"], c["out_c"], c["out_r"]))
    accf, rollf, valf = ((acc_loss, rollout_loss, validation_losses) if plain else
                         (acc_loss, G.rollout_loss_g, G.validation_losses_g))
    params = net.init_params(seed) if init_params is None else {k: np.array(v, dtype=dtype) for k, v in init_params.items()}
    ref = {k: v.copy() for k, v in params.items()}
    lam = float(c["pull_lambda"])
    arm = str(c["noise_arm"])
    if arm not in NOISE_ARMS:
        raise ValueError(arm)
    lik = bool(c["lik"])
    opt = Adam(params, lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    H, W = int(c["horizon"]), int(c["warmup"])
    seg_len = H + 1
    bs, spe = int(c["batch_size"]), int(c["steps_per_epoch"])
    aw, rw, clip = float(c["acc_weight"]), float(c["rollout_weight"]), float(c["grad_clip"])
    nseg = int(c["rollout_segments"])
    patience = int(c["max_epochs"]) + 1 if c["fixed_budget"] else int(c["patience"])
    chunks = arr.train_chunks(seg_len)
    seg_v = np.ascontiguousarray(arr.val_segments(seg_len, nseg), dtype=dtype)
    Xtr, ytr = arr.Xtr.astype(dtype, copy=False), arr.ytr.astype(dtype, copy=False)
    Xv, yv = arr.Xv.astype(dtype, copy=False), arr.yv.astype(dtype, copy=False)
    rng = np.random.default_rng(seed)
    nrng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xD1CE]))
    sd_v = float(arr.std[2])
    lik_state = None
    if lik:
        win = int(c["lik_window"])
        lch = ar_chunks(arr.train_frame, win)
        lval = fixed_windows(ar_chunks(arr.val_frame, win), win, 256)
        lrng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x11C]))
        eff0 = net.effective(params)
        res0 = np.stack([w[:, 3] - np.asarray(net.forward(eff0, w[:, :3]), np.float64) for w in fixed_windows(lch, win, 256)])
        rho0, sig0 = G.residual_ar1(res0)
        lik_state = {"p": {"u": np.array([np.arctanh(np.clip(rho0, -0.95, 0.95))]), "ls": np.array([np.log(sig0)])}}
        lik_state["opt"] = Adam(lik_state["p"], lr=float(c["lr"]))
        lik_state["scale"] = sig0 ** 2
        lik_state["rho0"], lik_state["sigma0"] = rho0, sig0

    def val_pair(eff):
        acc_v, roll_v = valf(net, eff, Xv, yv, seg_v, arr.std, D.DT, H, W)
        if lik:
            nll, _, _ = G.ar1_nll(net, eff, lval, float(lik_state["p"]["u"][0]), float(lik_state["p"]["ls"][0]))
            acc_v = lik_state["scale"] * nll
        return acc_v, roll_v

    best_val, best_params, best_epoch, since = float("inf"), None, 0, 0
    history, stopped = [], False
    if include_init:
        eff = net.effective(params)
        a0, r0 = val_pair(eff)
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
            if lik:
                w = sample_windows(lch, int(c["lik_windows_per_step"]), lrng, win)
                nll, du, dls = G.ar1_nll(net, eff, w, float(lik_state["p"]["u"][0]), float(lik_state["p"]["ls"][0]),
                                         geff, scale=aw * lik_state["scale"])
                acc = lik_state["scale"] * nll
            else:
                Xb, yb = noise_batch(arm, Xtr[idx], ytr[idx], sd_v, float(c["noise_eta"]), float(c["noise_alpha"]), nrng)
                acc = accf(net, eff, Xb, yb, geff, scale=aw)
            seg = D.sample_segments(chunks, nseg, rng, seg_len, dtype)
            roll = float("nan")
            if rw != 0.0:
                roll = rollf(net, eff, seg, arr.std, D.DT, H, W, geff, scale=rw)
            grads = net.param_grads(params, geff)
            if lam > 0.0:
                G.pull_penalty(params, ref, lam, grads)
            clip_grad_norm(grads, clip)
            opt.step(params, grads)
            if lik:
                s = aw * lik_state["scale"]
                lik_state["opt"].step(lik_state["p"], {"u": np.array([s * du]), "ls": np.array([s * dls])})
            ea.append(acc)
            er.append(roll)
            et.append(aw * acc + (rw * roll if rw != 0.0 else 0.0))
        eff = net.effective(params)
        acc_v, roll_v = val_pair(eff)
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
        if since >= patience:
            stopped = True
            break
    if best_params is None:
        raise RuntimeError("training produced no valid checkpoint")
    out = {"params": best_params, "history": history, "best_epoch": best_epoch, "best_val": best_val,
           "epochs_run": len([h for h in history if h["epoch"] > 0]), "stopped_early": stopped, "net": net,
           "final_params": copy.deepcopy(params)}
    if lik:
        out["ar1"] = {"rho": float(np.tanh(lik_state["p"]["u"][0])), "sigma": float(np.exp(lik_state["p"]["ls"][0])),
                      "rho_init": lik_state["rho0"], "sigma_init": lik_state["sigma0"]}
    if not plain:
        out["saturation"] = G.saturation(net, net.effective(best_params), Xv[:4096])
    return out


# ------------------------------------------------------------------ slots
LEADERS = ("Audi(A6)", "BMW(X5)", "Mercedes(AClass)", "Tesla(Model3)", "Audi(A8)")
FOLLOWERS = ("Audi(A6)", "BMW(X5)", "Mercedes(AClass)", "Tesla(Model3)")
SHORT = {"Audi(A6)": "Audi", "BMW(X5)": "BMW", "Mercedes(AClass)": "Mercedes", "Tesla(Model3)": "Tesla", "Audi(A8)": "A8"}
KEYMODES = ("type", "follower", "leader", "pair")


def slot_keys(keymode: str) -> list:
    """All slot keys (follower or None, leader or None) of a conditioning mode."""
    if keymode == "type":
        return [(None, None)]
    if keymode == "follower":
        return [(f, None) for f in FOLLOWERS]
    if keymode == "leader":
        return [(None, l) for l in LEADERS]
    if keymode == "pair":
        return [(f, l) for f in FOLLOWERS for l in LEADERS]
    raise ValueError(keymode)


def key_of_event(keymode: str, follower: str, leader: str):
    return {"type": (None, None), "follower": (follower, None), "leader": (None, leader), "pair": (follower, leader)}[keymode]


def slot_label(key) -> str:
    f, l = key
    if f is None and l is None:
        return ""
    return "_".join(([SHORT[f]] if f else []) + ([f"L{SHORT[l]}"] if l else []))


def slot_name(controller: str, key, seed: int) -> str:
    lab = slot_label(key)
    return f"{controller}_{lab}_seed{seed}" if lab else f"{controller}_seed{seed}"


def slot_seed(seed: int, keymode: str, key) -> int:
    if keymode == "type":
        return int(seed)
    ks = slot_keys(keymode)
    return int(seed) + 1000 * (ks.index(key) + 1)


class SlotThin(Exception):
    """No usable train / validation rollout data for a slot (caller falls back to the parent net)."""


def slot_arrays(arr: D.ControllerArrays, key) -> D.ControllerArrays:
    """Rows of the type-level arrays for one slot, keeping the type-level normalisation."""
    f, l = key

    def sel(fr):
        m = np.ones(len(fr), bool)
        if f is not None:
            m &= (fr["follower_vehicle"].astype(str) == f).to_numpy()
        if l is not None:
            m &= (fr["leader_vehicle"].astype(str) == l).to_numpy()
        return fr[m]
    trf, vaf = sel(arr.train_frame), sel(arr.val_frame)
    if len(trf) == 0 or len(vaf) == 0 or not D.make_chunks(trf, 81) or not D.make_chunks(vaf, 81):
        raise SlotThin(f"{arr.name}/{slot_label(key)}: train {len(trf)} / val {len(vaf)} rows, no rollout chunks")
    return D.ControllerArrays(name=f"{arr.name}/{slot_label(key)}", mean=arr.mean, std=arr.std,
                              Xtr=trf[D.INPUT_COLUMNS].to_numpy(np.float32), ytr=trf["a"].to_numpy(np.float32),
                              Xv=vaf[D.INPUT_COLUMNS].to_numpy(np.float32), yv=vaf["a"].to_numpy(np.float32),
                              train_frame=trf, val_frame=vaf)


# ------------------------------------------------------------------ run dirs, saving, loading
def run_dir(root: Path, config_id: str, name: str) -> Path:
    return Path(root) / "runs" / config_id / name


def is_complete(d: Path) -> bool:
    return (d / "manifest.json").exists() and (d / "params.npz").exists() and (d / "history.csv").exists()


def _savez(path: Path, p: dict, arr, c: dict):
    np.savez(path, **p, input_mean=arr.mean, input_std=arr.std, variant=np.array("unconstrained"),
             act=np.array(c["act"]), out_c=np.array(np.nan if c["out_c"] is None else c["out_c"]),
             out_r=np.array(np.nan if c["out_r"] is None else c["out_r"]))


def save_run(d: Path, entry: dict, controller: str, key, seed: int, arr, res: dict, wall: float, pairs_sha: str,
             extra: dict | None = None) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    c = {**DEFAULTS, **entry}
    c["out_c"], c["out_r"] = entry.get("out_c"), entry.get("out_r")
    if res.get("out_c_resolved") is not None:
        c["out_c"], c["out_r"] = res["out_c_resolved"]
    _savez(d / "params.npz", res["params"], arr, c)
    if "final_params" in res:
        _savez(d / "params_final.npz", res["final_params"], arr, c)
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {"config_id": entry["id"], "controller": controller, "key": list(key), "seed": seed, "config": c,
           "code_sha256": code_hashes(), "pairs_parquet_sha256": pairs_sha, "wall_time_s": wall,
           "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"], "best_val_loss": res["best_val"],
           "stopped_early": res["stopped_early"], "numpy_version": np.__version__,
           "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "n_params": int(sum(v.size for v in res["params"].values())), "train_rows": int(len(arr.Xtr)),
           "val_rows": int(len(arr.Xv)), "ar1": res.get("ar1"), "saturation": res.get("saturation"), **(extra or {})}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")
    return man


def load_g(d: Path, ckpt: str = "sel") -> BoundNet:
    """Bound net (callable x[n,3] -> a[n]) from a stage-1 / 6 / 10 run dir. ckpt: sel | final."""
    f = Path(d) / ("params_final.npz" if ckpt == "final" else "params.npz")
    z = np.load(f)
    act = str(z["act"]) if "act" in z.files else "tanh"
    oc = float(z["out_c"]) if "out_c" in z.files else float("nan")
    orr = float(z["out_r"]) if "out_r" in z.files else float("nan")
    bounded = np.isfinite(oc)
    p = {k: z[k].astype(np.float32) for k in KEYS}
    if str(z["variant"]) == "monotone" or (act == "tanh" and not bounded):
        net = AccNet(str(z["variant"]), z["input_mean"], z["input_std"], np.float32)
    else:
        net = G.GNet(z["input_mean"], z["input_std"], np.float32, act, oc if bounded else None, orr if bounded else None)
    return BoundNet(net, p)


def load_parent(d: Path, ckpt: str = "sel", dtype=np.float32):
    """(params, mean, std, act) of a stage-1 / 10 parent (unconstrained only)."""
    z = np.load(Path(d) / ("params_final.npz" if ckpt == "final" else "params.npz"))
    if str(z["variant"]) != "unconstrained":
        raise ValueError(f"parent {d} is not an unconstrained net")
    return ({k: np.array(z[k], dtype=dtype) for k in KEYS}, np.array(z["input_mean"]), np.array(z["input_std"]),
            str(z["act"]) if "act" in z.files else "tanh")


def parent_dir(entry: dict, controller: str, seed: int, roots: dict, cv_prefix: str | None = None) -> Path:
    """Parent run dir. roots: {"stage1": Results/stage1, "stage10": Results/stage10, "stage4cv": Results/stage4/cv}."""
    src = entry.get("parent_src", "stage1")
    if cv_prefix is not None:
        if src != "stage1":
            raise ValueError(f"{entry['id']}: CV needs stage-1/4 parents (got {src})")
        return Path(roots["stage4cv"]) / "runs" / entry["parent"] / f"{cv_prefix}_seed{seed}"
    return Path(roots[src]) / "runs" / entry["parent"] / f"{controller}_seed{seed}"


def fit_slot(entry: dict, controller: str, key, seed: int, arr_type: D.ControllerArrays, *, pdir: Path | None = None,
             log=None) -> tuple:
    """Train one task on type-level arrays. Returns (res, arr_used, extra manifest).
    model "u-type": net from scratch on all type rows. model "v-ft": fine-tune the parent on the slot's rows
    (slot with no usable rollout data -> the parent net itself is stored, manifest fallback_parent=true)."""
    cfg = {**DEFAULTS, **entry}
    model = entry["model"]
    if model == "u-type":
        res = train_g(arr_type, cfg, int(seed), log=log)
        return res, arr_type, {"slot_seed": int(seed)}
    if model != "v-ft":
        raise ValueError(f"unknown model {model}")
    params, pm, ps, pact = load_parent(pdir, entry.get("parent_ckpt", "sel"))
    if not (np.allclose(pm, arr_type.mean, rtol=1e-6, atol=1e-6) and np.allclose(ps, arr_type.std, rtol=1e-6, atol=1e-6)):
        raise ValueError(f"parent normalisation {pdir} differs from the data's type-level mean/std")
    if pact != cfg["act"]:
        raise ValueError(f"{entry['id']}: parent activation {pact} != config {cfg['act']}")
    extra = {"parent_dir": str(pdir)}
    resolved = None
    if entry.get("bound"):
        c_, r_ = G.bound_from_quantiles(arr_type.ytr, float(entry.get("bound_lo", 0.1)), float(entry.get("bound_hi", 99.9)))
        cfg["out_c"], cfg["out_r"], resolved = c_, r_, (c_, r_)
        params = G.bounded_init_from_linear(params, c_, r_)
        extra.update(bound_c=c_, bound_r=r_)
    try:
        a = slot_arrays(arr_type, key)
    except SlotThin as exc:
        a = arr_type
        # parent itself (re-parametrised if bounded) as the slot net; no training
        net = (AccNet("unconstrained", a.mean, a.std, np.float32) if is_plain(cfg) else
               G.GNet(a.mean, a.std, np.float32, cfg["act"], cfg["out_c"], cfg["out_r"]))
        res = {"params": {k: np.array(v) for k, v in params.items()}, "history": [{"epoch": 0, "val_total": float("nan")}],
               "best_epoch": 0, "best_val": float("nan"), "epochs_run": 0, "stopped_early": False, "net": net}
        res["out_c_resolved"] = resolved
        return res, a, {**extra, "fallback_parent": True, "fallback_reason": str(exc)}
    a.mean, a.std = pm, ps
    res = train_g(a, {**cfg, "model": "v-ft"}, slot_seed(seed, entry.get("key", "follower"), key), log=log, init_params=params,
                  include_init=bool(entry.get("include_parent", True)))
    res["out_c_resolved"] = resolved
    return res, a, {**extra, "slot_seed": slot_seed(seed, entry.get("key", "follower"), key), "fallback_parent": False}
