"""Stage 8 (RUNS ON THE HPC ONLY; never imported locally - torch is not available on the Windows box).

Independent autograd (PyTorch) implementation of
  U-roll-T : unconstrained 3-64-64-1 tanh MLP per controller type, acc MSE + rollout loss (Subhi train.py semantics)
  V-ft-T   : per (type, follower vehicle) fine-tune of the U-roll-T type net of the same seed (Stage-6 V-ft semantics)
Data split / normalisation = Subhi training_data.py (statement-for-statement copy of the numpy port stage0/subhi_data.py;
the split itself uses the frozen phantomjam.splits.assign_split).

Exports (per fitted net, directory <out>/runs/<config_id>/<name>/) exactly the layout our numpy loaders read:
  params.npz   W1 (64,3) b1 (64,) W2 (64,64) b2 (64,) W3 (1,64) b3 (1,)  [torch nn.Linear layout == numpy layout],
               input_mean, input_std (float32), variant="unconstrained", best_epoch
  history.csv, manifest.json (manifest written last = completeness marker)
  U-roll-T name: <type>_seed<k>            V-ft-T name: <type>_<Audi|BMW|Mercedes|Tesla>_seed<k>

Run:  PYTHONPATH=~/dl_stage8/code python -m phantomjam.stage8.torch_train --seeds 0 1 2 --out ~/dl_stage8/out
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from phantomjam.config import load_config
from phantomjam.splits import assign_split

INPUT_COLUMNS = ["gap", "dv", "v"]
CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]
EARLY_STOPPING_RUNS = {"human": "2019-07-04_platoon3", "ACC-max": "2019-07-04_platoon4"}
EARLY_STOPPING_FRACTION = 0.15
EARLY_STOPPING_BUFFER_S = 60.0
ROLLOUT_COLUMNS = ["x", "v", "x_lead", "v_lead", "t"]
DT = 0.1
VEHICLES = ("Audi(A6)", "BMW(X5)", "Mercedes(AClass)", "Tesla(Model3)")
VEH_SHORT = {"Audi(A6)": "Audi", "BMW(X5)": "BMW", "Mercedes(AClass)": "Mercedes", "Tesla(Model3)": "Tesla"}

UROLL = dict(lr=1e-3, weight_decay=0.0, batch_size=4096, grad_clip=10.0, acc_weight=1.0, rollout_weight=1.0,
             horizon=80, warmup=30, rollout_segments=256, steps_per_epoch=300, max_epochs=100, patience=10)
VFT = {**UROLL, "lr": 3e-4, "max_epochs": 30, "patience": 5, "include_parent": True}


# ===================================================================== data (copy of stage0/subhi_data.py logic)
@dataclass
class ControllerData:
    controller_type: str
    train: pd.DataFrame
    validation: pd.DataFrame
    input_mean: np.ndarray
    input_std: np.ndarray


def carve_early_stopping_block(frame, controller_type, run_id, fraction=EARLY_STOPPING_FRACTION,
                               buffer_s=EARLY_STOPPING_BUFFER_S):
    eligible = frame[(frame["controller_type"] == controller_type) & (frame["run_id"] == run_id)
                     & (frame["_base_split"] == "train")].copy()
    if eligible.empty:
        raise ValueError(f"No training rows found for {controller_type} in {run_id}")
    spans = eligible.groupby(["run_id", "chunk_id"], observed=True)["t"].agg(start="min", end="max")
    t0, t1 = spans["start"].min(), spans["end"].max()
    cutoff = t0 + (1.0 - fraction) * (t1 - t0)
    early_keys = set(spans.index[spans["start"] >= cutoff])
    buffer_keys = set(spans.index[(spans["start"] < cutoff) & (spans["end"] > cutoff - buffer_s)])
    rows = frame[(frame["controller_type"] == controller_type) & (frame["run_id"] == run_id)
                 & (frame["_base_split"] == "train")]
    keys = pd.MultiIndex.from_arrays([rows["run_id"].astype(str), rows["chunk_id"].astype(str)])
    early_keys = {(str(a), str(b)) for a, b in early_keys}
    buffer_keys = {(str(a), str(b)) for a, b in buffer_keys}
    early = frame.loc[rows.index[keys.isin(early_keys)]].copy()
    buf = frame.loc[rows.index[keys.isin(buffer_keys)]].copy()
    return early, buf


def prepare_controller_data(frame, controller_type) -> ControllerData:
    controller = frame[frame["controller_type"] == controller_type].copy()
    if controller.empty:
        raise ValueError(f"No rows found for {controller_type}")
    early = pd.DataFrame(columns=controller.columns)
    buffer = pd.DataFrame(columns=controller.columns)
    if controller_type == "ACC-min":
        validation = controller[controller["_base_split"] == "val"].copy()
    else:
        early, buffer = carve_early_stopping_block(controller, controller_type, EARLY_STOPPING_RUNS[controller_type])
        validation = early.copy()
    train = controller[controller["_base_split"] == "train"].copy()
    train = train.drop(index=early.index.union(buffer.index))
    if train.empty:
        raise ValueError(f"Training set is empty for {controller_type}")
    x = train[INPUT_COLUMNS].to_numpy(dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 1e-8)):
        raise ValueError(f"bad input statistics for {controller_type}")
    return ControllerData(controller_type, train, validation, mean.astype(np.float32), std.astype(np.float32))


def build_datasets(pairs: pd.DataFrame) -> dict:
    cfg = load_config("Configs/splits/by_run_time_blocks.toml")
    labels = assign_split(pairs, cfg)
    if len(pairs) != len(labels):
        raise ValueError("Split labels and pair table have different lengths")
    frame = pairs.copy()
    frame["_base_split"] = labels.reindex(frame.index)
    if frame["_base_split"].isna().any():
        raise ValueError("Some rows have no assigned base split")
    return {c: prepare_controller_data(frame, c) for c in CONTROLLER_TYPES}


def make_chunks(frame: pd.DataFrame, seg_len: int = 81, dt: float = DT) -> list:
    chunks = []
    for _, group in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        group = group.sort_values("t")
        if len(group) < seg_len:
            continue
        if not np.allclose(np.diff(group["t"].to_numpy(dtype=np.float32)), dt, atol=0.02):
            continue
        chunks.append(group[ROLLOUT_COLUMNS].to_numpy(dtype=np.float32))
    return chunks


def fixed_segments(chunks: list, seg_len: int = 81, count: int = 256) -> np.ndarray:
    cand = []
    for chunk in chunks:
        last_start = len(chunk) - seg_len
        if last_start < 0:
            continue
        for start in np.linspace(0, last_start, num=min(4, last_start + 1), dtype=int):
            cand.append(chunk[start:start + seg_len])
    if not cand:
        raise ValueError("No valid rollout segments in validation data")
    if len(cand) > count:
        idx = np.linspace(0, len(cand) - 1, count, dtype=int)
        cand = [cand[i] for i in idx]
    return np.stack(cand)


class ChunkStore:
    """All training chunks concatenated on the device; segments are sampled on the device."""

    def __init__(self, chunks: list, device, seg_len: int = 81):
        self.seg_len = seg_len
        self.cat = torch.as_tensor(np.concatenate([c[:, :4] for c in chunks]), dtype=torch.float32, device=device)
        lens = np.array([len(c) for c in chunks], dtype=np.int64)
        self.ln = torch.as_tensor(lens, device=device)
        self.off = torch.as_tensor(np.concatenate([[0], np.cumsum(lens)[:-1]]), device=device)
        self.ar = torch.arange(seg_len, device=device)
        self.n_chunks = len(chunks)

    def sample(self, n: int, gen: torch.Generator) -> torch.Tensor:
        dev = self.cat.device
        j = torch.randint(0, self.n_chunks, (n,), generator=gen, device=dev)
        ln = self.ln[j]
        start = (torch.rand(n, generator=gen, device=dev) * (ln - (self.seg_len - 1)).float()).long()
        start = torch.minimum(start, ln - self.seg_len)             # start in [0, len-seg_len] like rng.integers
        return self.cat[(self.off[j] + start)[:, None] + self.ar[None, :]]          # (n, seg_len, 4)


class Slot:
    """Train/val tensors of one fit (a type, or a (type, vehicle) slice) + normalisation."""

    def __init__(self, name, train_frame, val_frame, mean, std, device, nseg=256, seg_len=81):
        self.name, self.device = name, device
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=device)
        self.Xtr, self.ytr = t(train_frame[INPUT_COLUMNS].to_numpy(np.float32)), t(train_frame["a"].to_numpy(np.float32))
        self.Xv, self.yv = t(val_frame[INPUT_COLUMNS].to_numpy(np.float32)), t(val_frame["a"].to_numpy(np.float32))
        self.store = ChunkStore(make_chunks(train_frame, seg_len), device, seg_len)
        self.seg_v = t(fixed_segments(make_chunks(val_frame, seg_len), seg_len, nseg)[:, :, :4])
        self.train_rows, self.val_rows = len(train_frame), len(val_frame)


def type_slot(d: ControllerData, device) -> Slot:
    return Slot(d.controller_type, d.train, d.validation, d.input_mean, d.input_std, device)


def vehicle_slot(d: ControllerData, vehicle: str, device) -> Slot:
    """Rows of one follower vehicle; the type-level normalisation is kept (V-ft)."""
    tr = d.train[d.train["follower_vehicle"].astype(str) == vehicle]
    va = d.validation[d.validation["follower_vehicle"].astype(str) == vehicle]
    if tr.empty or va.empty:
        raise ValueError(f"{d.controller_type}/{vehicle}: empty train ({len(tr)}) or validation ({len(va)}) rows")
    return Slot(f"{d.controller_type}/{VEH_SHORT[vehicle]}", tr, va, d.input_mean, d.input_std, device)


# ===================================================================== model + losses
class AccMLP(nn.Module):
    """3 -> 64 -> 64 -> 1 tanh, UNCONSTRAINED nn.Linear (PyTorch default init); z = (x-mean)/std with z[...,2] negated."""

    def __init__(self, mean, std):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(3, 64), nn.Linear(64, 64), nn.Linear(64, 1)
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, np.float32)))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, np.float32)))
        self.register_buffer("sign", torch.tensor([1.0, 1.0, -1.0]))

    def forward(self, x):
        z = ((x - self.mean) / self.std) * self.sign
        return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(z))))).squeeze(-1)

    def export_params(self) -> dict:
        g = lambda t: t.detach().cpu().numpy().astype(np.float32)
        return {"W1": g(self.fc1.weight), "b1": g(self.fc1.bias), "W2": g(self.fc2.weight), "b2": g(self.fc2.bias),
                "W3": g(self.fc3.weight), "b3": g(self.fc3.bias)}

    def load_params(self, p: dict) -> None:
        with torch.no_grad():
            for lin, w, b in ((self.fc1, "W1", "b1"), (self.fc2, "W2", "b2"), (self.fc3, "W3", "b3")):
                lin.weight.copy_(torch.as_tensor(p[w])); lin.bias.copy_(torch.as_tensor(p[b]))


def rollout_loss(model, seg, input_std, dt=DT, warmup=30, horizon=80):
    """seg (n, horizon+1, 4) columns x, v, x_lead, v_lead. Subhi rollout_loss: semi-implicit Euler with a speed floor 0,
    0.5*(mean normalised speed err^2 + mean normalised gap err^2) over the steps after the warm-up."""
    x_true, v_true, x_lead, v_lead = seg[..., 0], seg[..., 1], seg[..., 2], seg[..., 3]
    x_pred, v_pred = x_true[:, 0], v_true[:, 0]
    gap_scale, speed_scale = float(input_std[0]), float(input_std[2])
    se, ge = [], []
    for step in range(horizon):
        gap = x_lead[:, step] - x_pred
        dv = v_lead[:, step] - v_pred
        a = model(torch.stack([gap, dv, v_pred], dim=1))
        v_pred = torch.clamp(v_pred + a * dt, min=0.0)
        x_pred = x_pred + v_pred * dt
        if step >= warmup:
            true_gap = x_lead[:, step + 1] - x_true[:, step + 1]
            pred_gap = x_lead[:, step + 1] - x_pred
            se.append(((v_pred - v_true[:, step + 1]) / speed_scale) ** 2)
            ge.append(((pred_gap - true_gap) / gap_scale) ** 2)
    return 0.5 * (torch.stack(se).mean() + torch.stack(ge).mean())


@torch.no_grad()
def validation_losses(model, slot: Slot, cfg):
    model.eval()
    pred = torch.cat([model(slot.Xv[s:s + 8192]) for s in range(0, len(slot.Xv), 8192)])
    acc = F.mse_loss(pred, slot.yv)
    roll = rollout_loss(model, slot.seg_v, slot.std, DT, int(cfg["warmup"]), int(cfg["horizon"]))
    return float(acc.item()), float(roll.item())


def train_loop(slot: Slot, cfg: dict, model: AccMLP, seed: int, log=print, include_init: bool = False) -> dict:
    """Subhi train_one_model loop (Adam, clip, 300 steps/epoch, selection on val_total, patience)."""
    dev = slot.device
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    aw, rw, clip = float(cfg["acc_weight"]), float(cfg["rollout_weight"]), float(cfg["grad_clip"])
    bs, spe, nseg = int(cfg["batch_size"]), int(cfg["steps_per_epoch"]), int(cfg["rollout_segments"])
    H, W = int(cfg["horizon"]), int(cfg["warmup"])
    best_val, best_state, best_epoch, since = float("inf"), None, 0, 0
    history, stopped = [], False
    if include_init:
        a0, r0 = validation_losses(model, slot, cfg)
        best_val, best_state = aw * a0 + rw * r0, copy.deepcopy(model.state_dict())
        history.append({"epoch": 0, "train_acc": np.nan, "train_rollout": np.nan, "train_total": np.nan,
                        "val_acc": a0, "val_rollout": r0, "val_total": best_val, "seconds": 0.0})
    for epoch in range(1, int(cfg["max_epochs"]) + 1):
        t0 = time.perf_counter()
        model.train()
        acc_log = []
        for _ in range(spe):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, len(slot.Xtr), (bs,), generator=gen, device=dev)
            acc = F.mse_loss(model(slot.Xtr[idx]), slot.ytr[idx])
            roll = rollout_loss(model, slot.store.sample(nseg, gen), slot.std, DT, W, H)
            total = aw * acc + rw * roll
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            acc_log.append(torch.stack([acc.detach(), roll.detach()]))
        m = torch.stack(acc_log).mean(0).cpu().numpy()
        acc_v, roll_v = validation_losses(model, slot, cfg)
        total_v = aw * acc_v + rw * roll_v
        row = {"epoch": epoch, "train_acc": float(m[0]), "train_rollout": float(m[1]),
               "train_total": float(aw * m[0] + rw * m[1]), "val_acc": acc_v, "val_rollout": roll_v,
               "val_total": total_v, "seconds": time.perf_counter() - t0}
        history.append(row)
        log(f"{slot.name} seed {seed} epoch {epoch:03d}/{cfg['max_epochs']} train={row['train_total']:.5f} "
            f"val={total_v:.5f} acc_val={acc_v:.5f} roll_val={roll_v:.5f} ({row['seconds']:.1f}s)")
        if total_v < best_val:
            best_val, best_state, best_epoch, since = total_v, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            since += 1
        if since >= int(cfg["patience"]):
            stopped = True
            break
    if best_state is None:
        raise RuntimeError("training produced no valid checkpoint")
    model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "best_val": best_val, "stopped_early": stopped,
            "epochs_run": len([h for h in history if h["epoch"] > 0])}


# ===================================================================== export
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def is_complete(d: Path) -> bool:
    return all((d / n).exists() for n in ("manifest.json", "params.npz", "history.csv"))


def export_run(d: Path, model: AccMLP, slot: Slot, res: dict, wall: float, meta: dict) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    p = model.export_params()
    np.savez(d / "params.npz", **p, input_mean=slot.mean, input_std=slot.std, variant=np.array("unconstrained"),
             best_epoch=np.array(res["best_epoch"]))
    pd.DataFrame(res["history"]).to_csv(d / "history.csv", index=False)
    man = {**meta, "wall_time_s": wall, "epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"],
           "best_val_loss": res["best_val"], "stopped_early": res["stopped_early"], "torch_version": torch.__version__,
           "numpy_version": np.__version__, "device": str(slot.device),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "dtype": "float32",
           "n_params": int(sum(v.size for v in p.values())), "train_rows": slot.train_rows, "val_rows": slot.val_rows}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")                    # manifest last = completeness marker
    return man


def load_npz_model(d: Path, device) -> AccMLP:
    z = np.load(Path(d) / "params.npz")
    m = AccMLP(z["input_mean"], z["input_std"]).to(device)
    m.load_params({k: z[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")})
    return m


def slot_slug(ctl, vehicle, seed):
    return f"{ctl}_seed{seed}" if vehicle is None else f"{ctl}_{VEH_SHORT[vehicle]}_seed{seed}"


# ===================================================================== orchestration
def fit_uroll(d: ControllerData, seed: int, out: Path, device, cfg: dict, meta0: dict, log=print):
    run = out / "runs" / "U-roll-T" / slot_slug(d.controller_type, None, seed)
    if is_complete(run):
        log(f"skip complete {run}")
        return run
    torch.manual_seed(seed)                                  # nn.Linear default init stream
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    slot = type_slot(d, device)
    model = AccMLP(slot.mean, slot.std).to(device)
    t0 = time.time()
    res = train_loop(slot, cfg, model, seed, log=log)
    export_run(run, model, slot, res, time.time() - t0,
               {**meta0, "config_id": "U-roll-T", "controller": d.controller_type, "vehicle": None, "seed": seed,
                "config": cfg})
    return run


def fit_vft(d: ControllerData, vehicle: str, seed: int, parent_dir: Path, out: Path, device, cfg: dict, meta0: dict,
            log=print):
    vi = VEHICLES.index(vehicle)
    slot_seed = int(seed) + 1000 * (vi + 1)
    run = out / "runs" / "V-ft-T" / slot_slug(d.controller_type, vehicle, seed)
    if is_complete(run):
        log(f"skip complete {run}")
        return run
    model = load_npz_model(parent_dir, device)
    if not (np.allclose(model.mean.cpu().numpy(), d.input_mean, rtol=1e-6, atol=1e-6)
            and np.allclose(model.std.cpu().numpy(), d.input_std, rtol=1e-6, atol=1e-6)):
        raise ValueError("parent normalisation differs from the data's type-level mean/std")
    slot = vehicle_slot(d, vehicle, device)
    slot.mean, slot.std = model.mean.cpu().numpy(), model.std.cpu().numpy()   # keep the parent's normalisation exactly
    t0 = time.time()
    res = train_loop(slot, cfg, model, slot_seed, log=log, include_init=bool(cfg.get("include_parent", True)))
    export_run(run, model, slot, res, time.time() - t0,
               {**meta0, "config_id": "V-ft-T", "controller": d.controller_type, "vehicle": vehicle, "seed": seed,
                "slot_seed": slot_seed, "parent_dir": str(parent_dir), "config": cfg})
    return run


def data_check(datasets: dict, path: Path) -> None:
    rep = {}
    for c, d in datasets.items():
        rep[c] = {"train_rows": len(d.train), "val_rows": len(d.validation), "mean": d.input_mean.tolist(),
                  "std": d.input_std.tolist(),
                  "per_vehicle": {v: [int((d.train["follower_vehicle"].astype(str) == v).sum()),
                                      int((d.validation["follower_vehicle"].astype(str) == v).sum())] for v in VEHICLES}}
    path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(Path.home() / "dl_stage8/data/astazero/pairs.parquet"))
    ap.add_argument("--out", default=str(Path.home() / "dl_stage8/out"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--types", nargs="+", default=CONTROLLER_TYPES)
    ap.add_argument("--stages", nargs="+", default=["uroll", "vft"])
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else (a.device if a.device != "auto" else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__} device {device} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)
    pairs = pd.read_parquet(a.pairs)
    meta0 = {"pairs_parquet_sha256": sha256(a.pairs)}
    datasets = build_datasets(pairs)
    data_check(datasets, out / f"data_check_{'_'.join(map(str, a.seeds))}.json")
    log = lambda s: print(s, flush=True)
    for seed in a.seeds:
        parents = {}
        for c in a.types:
            if "uroll" in a.stages:
                parents[c] = fit_uroll(datasets[c], seed, out, device, UROLL, meta0, log)
            else:
                parents[c] = out / "runs" / "U-roll-T" / slot_slug(c, None, seed)
        if "vft" in a.stages:
            for c in a.types:
                for v in VEHICLES:
                    fit_vft(datasets[c], v, seed, parents[c], out, device, VFT, meta0, log)
        log(f"=== seed {seed} done ===")
    (out / f"DONE_{'_'.join(map(str, a.seeds))}.txt").write_text("done\n")


if __name__ == "__main__":
    main()
