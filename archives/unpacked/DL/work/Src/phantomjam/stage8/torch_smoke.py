"""Stage 8 smoke test (login node CPU, <= 2 min). 1 epoch x 5 steps of U-roll-T and one V-ft-T slot for one controller;
checks shapes, export -> numpy forward == torch forward (<= 1e-5), torch rollout loss == independent float64 numpy
rollout loss, exported-file layout and that the V-ft parent epoch 0 is a candidate.

  PYTHONPATH=~/dl_stage8/code python -m phantomjam.stage8.torch_smoke [--type ACC-max] [--pairs ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phantomjam.stage8 import torch_train as T


def np_forward(z, x):
    """Independent numpy forward from the exported npz (same formula as local stage1 AccNet)."""
    x = np.asarray(x, np.float32)
    u = (x - z["input_mean"]) / z["input_std"]
    u[..., 2] *= -1
    h1 = np.tanh(u @ z["W1"].T + z["b1"])
    h2 = np.tanh(h1 @ z["W2"].T + z["b2"])
    return h2 @ z["W3"][0] + z["b3"][0]


def np_rollout_loss(z, seg, dt=0.1, warmup=30, horizon=80):
    seg = seg.astype(np.float64)
    zz = {k: np.asarray(z[k], np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3", "input_mean", "input_std")}
    x_t, v_t, x_l, v_l = seg[..., 0], seg[..., 1], seg[..., 2], seg[..., 3]
    x, v = x_t[:, 0].copy(), v_t[:, 0].copy()
    gs, ss = float(zz["input_std"][0]), float(zz["input_std"][2])
    se, ge = [], []
    for k in range(horizon):
        a = np_forward(zz, np.stack([x_l[:, k] - x, v_l[:, k] - v, v], 1))
        v = np.maximum(v + a * dt, 0.0)
        x = x + v * dt
        if k >= warmup:
            se.append(((v - v_t[:, k + 1]) / ss) ** 2)
            ge.append((((x_l[:, k + 1] - x) - (x_l[:, k + 1] - x_t[:, k + 1])) / gs) ** 2)
    return 0.5 * (np.mean(se) + np.mean(ge))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default="ACC-max")
    ap.add_argument("--pairs", default=str(Path.home() / "dl_stage8/data/astazero/pairs.parquet"))
    ap.add_argument("--out", default=str(Path.home() / "dl_stage8/smoke_out"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    dev = torch.device("cpu")
    out = Path(a.out)
    pairs = pd.read_parquet(a.pairs)
    ds = T.build_datasets(pairs)
    T.data_check(ds, out.parent / "smoke_data_check.json") if out.parent.exists() else None
    d = ds[a.type]
    print(f"[{time.time()-t0:5.1f}s] data ok: {a.type} train {len(d.train)} val {len(d.validation)} "
          f"mean {d.input_mean} std {d.input_std}", flush=True)
    cfg = {**T.UROLL, "steps_per_epoch": 5, "max_epochs": 1, "patience": 10}
    vcfg = {**T.VFT, "steps_per_epoch": 5, "max_epochs": 1, "patience": 5}
    meta0 = {"pairs_parquet_sha256": "smoke"}
    ok = {}

    # ---- U-roll-T
    run = T.fit_uroll(d, 0, out, dev, cfg, meta0)
    assert T.is_complete(run)
    z = np.load(run / "params.npz")
    shapes = {k: z[k].shape for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    assert shapes == {"W1": (64, 3), "b1": (64,), "W2": (64, 64), "b2": (64,), "W3": (1, 64), "b3": (1,)}, shapes
    assert str(z["variant"]) == "unconstrained" and z["input_mean"].shape == (3,) and z["input_std"].shape == (3,)
    assert all(z[k].dtype == np.float32 for k in ("W1", "b1", "W2", "b2", "W3", "b3", "input_mean", "input_std"))
    assert np.allclose(z["input_mean"], d.input_mean) and np.allclose(z["input_std"], d.input_std)
    ok["uroll_layout"] = True

    def fwd_diff(npz_dir):
        m = T.load_npz_model(npz_dir, dev)
        zz = np.load(Path(npz_dir) / "params.npz")
        rng = np.random.default_rng(0)
        X = np.concatenate([d.train[T.INPUT_COLUMNS].to_numpy(np.float32)[:2000],
                            np.stack([rng.uniform(1, 80, 500), rng.uniform(-8, 8, 500), rng.uniform(0, 35, 500)], 1).astype(np.float32)])
        with torch.no_grad():
            at = m(torch.as_tensor(X)).numpy()
        an = np_forward(zz, X)
        return float(np.max(np.abs(at - an)))

    dif = fwd_diff(run)
    print(f"U-roll-T export->numpy forward max |diff| = {dif:.2e}", flush=True)
    assert dif <= 1e-5
    ok["uroll_forward_maxdiff"] = dif

    # ---- rollout-loss cross-check (torch float32 vs numpy float64, on the fixed validation segments)
    slot = T.type_slot(d, dev)
    m = T.load_npz_model(run, dev)
    with torch.no_grad():
        rt = float(T.rollout_loss(m, slot.seg_v, slot.std).item())
    rn = float(np_rollout_loss(z, slot.seg_v.numpy()))
    print(f"validation rollout loss torch {rt:.6f} numpy64 {rn:.6f} rel diff {abs(rt-rn)/abs(rn):.2e}", flush=True)
    assert abs(rt - rn) / abs(rn) < 1e-3
    ok["rollout_rel_diff"] = abs(rt - rn) / abs(rn)

    # ---- sampler: shapes and validity
    gen = torch.Generator(device=dev); gen.manual_seed(1)
    seg = slot.store.sample(256, gen)
    assert seg.shape == (256, 81, 4)
    assert torch.isfinite(seg).all() and bool(((seg[:, 1:, 0] - seg[:, :-1, 0]) * 10 - seg[:, 1:, 1]).abs().max() < 5.0)  # x step ~ v dt (contiguous)
    ok["sampler_shape"] = True

    # ---- V-ft-T (first vehicle)
    veh = T.VEHICLES[0]
    vrun = T.fit_vft(d, veh, 0, run, out, dev, vcfg, meta0)
    assert T.is_complete(vrun)
    vz = np.load(vrun / "params.npz")
    assert np.allclose(vz["input_mean"], z["input_mean"]) and np.allclose(vz["input_std"], z["input_std"])
    h = pd.read_csv(vrun / "history.csv")
    assert list(h.epoch) == [0, 1], h
    man = json.loads((vrun / "manifest.json").read_text())
    assert man["slot_seed"] == 1000 and man["best_epoch"] in (0, 1)
    vdif = fwd_diff(vrun)
    print(f"V-ft-T export->numpy forward max |diff| = {vdif:.2e}; best_epoch {man['best_epoch']} "
          f"val {man['best_val_loss']:.5f}", flush=True)
    assert vdif <= 1e-5
    ok["vft_forward_maxdiff"] = vdif
    ok["vft_best_epoch"] = man["best_epoch"]
    print("SMOKE PASSED", json.dumps(ok), f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
