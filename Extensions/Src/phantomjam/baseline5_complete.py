"""Complete the missing per-controller networks of registered baseline 5.

The preserved HPC artifact contains only ``human`` and ``acc-min``; the registered
baseline has three independent networks. This module trains *only* the missing
controller(s) using the exact schedule of ``baseline5.train_baseline5``: per-controller
seeding, the same architecture, rollout loss, validation rule and normalisation fold.
Existing controllers are loaded, never retrained.

    python -m phantomjam.baseline5_complete --device cpu
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from phantomjam.baseline5 import full_validation, predict, rollout_losses, sample_segments, segment_bank
from phantomjam.config import load_config, repo_root
from phantomjam.learn_data import TYPES, load_learning_data
from phantomjam.models import CFMLP
from phantomjam.replay import replay_events
from phantomjam.assess import score_available


def fold(net, mean, scale):
    """Fold the controller's normalisation into the first affine layer."""
    local_mean = mean[[0, 2, 1]] * torch.tensor([1., 1., -1.])
    local_scale = scale[[0, 2, 1]]
    with torch.no_grad():
        weight = net[0].weight.clone()
        net[0].weight.copy_(weight / local_scale)
        net[0].bias.sub_(weight @ (local_mean / local_scale))
    return net


def train_controller(typ, data, cfg, out, device):
    tr = data["train"]["frame"]
    tr = tr[tr.controller_type == typ]
    va = data["val"]["frame"]
    va = va[va.controller_type == typ]
    if not len(tr) or not len(va):
        raise ValueError(f"Missing train/validation for {typ}")
    x = torch.as_tensor(tr[["gap", "dv", "v"]].to_numpy(np.float32), device=device)
    y = torch.as_tensor(tr.a.to_numpy(np.float32), device=device)
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1e-5)
    train_bank, val_bank = segment_bank(tr), segment_bank(va)
    rng = np.random.default_rng(cfg["seed"])
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                        nn.Linear(64, 1)).to(device)
    type_path = out / typ.lower()
    type_path.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["max_epochs"]
    steps = min(math.ceil(len(x) / cfg["batch_size"]), cfg["steps_per_epoch"])
    best, bad, history, start_epoch = float("inf"), 0, [], 0
    if (type_path / "last.pt").exists():
        ck = torch.load(type_path / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["numpy_rng"]
        generator.set_state(ck["torch_rng"].cpu())
        best, bad, history, start_epoch = ck["best"], ck["bad"], ck["history"], ck["epoch"] + 1
    if start_epoch == 0:
        net.eval()
        with torch.no_grad():
            initial_gap, _ = full_validation(net, val_bank, mean, scale, device)
        best = float(initial_gap)
        torch.save({"net": net.state_dict(), "optimizer": opt.state_dict(),
                    "numpy_rng": rng.bit_generator.state, "torch_rng": generator.get_state(),
                    "mean": mean.detach().cpu(), "scale": scale.detach().cpu(),
                    "best": best, "bad": 0, "history": [], "epoch": -1}, type_path / "best.pt")
    for epoch in range(start_epoch, epochs):
        tick = time.perf_counter()
        net.train()
        losses, accs, rolls = [], [], []
        order = torch.randperm(len(x), device=device, generator=generator)[:steps * cfg["batch_size"]]
        for step in range(steps):
            ix = order[step * cfg["batch_size"]:(step + 1) * cfg["batch_size"]]
            acc_loss = (predict(net, x[ix], mean, scale) - y[ix]).square().mean()
            seg = sample_segments(train_bank, cfg["rollout_segments"], rng, device)
            roll_loss, _, _ = rollout_losses(net, seg, mean, scale)
            loss = cfg["acc_weight"] * acc_loss + cfg["rollout_weight"] * roll_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite baseline5 training loss for {typ}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            accs.append(float(acc_loss.detach()))
            rolls.append(float(roll_loss.detach()))
        net.eval()
        with torch.no_grad():
            val_gap, val_speed = full_validation(net, val_bank, mean, scale, device)
            vx = torch.as_tensor(va[["gap", "dv", "v"]].to_numpy(np.float32), device=device)
            vy = torch.as_tensor(va.a.to_numpy(np.float32), device=device)
            val_acc = float((predict(net, vx, mean, scale) - vy).square().mean())
        row = {"epoch": epoch, "train_total": float(np.mean(losses)),
               "train_acc_mse": float(np.mean(accs)), "train_rollout": float(np.mean(rolls)),
               "val_gap_rmse_m": float(val_gap), "val_speed_rmse_mps": float(val_speed),
               "val_acc_mse": val_acc, "seconds": time.perf_counter() - tick}
        history.append(row)
        improved = row["val_gap_rmse_m"] < best - 1e-8
        if improved:
            best, bad = row["val_gap_rmse_m"], 0
        else:
            bad += 1
        ck = {"net": net.state_dict(), "optimizer": opt.state_dict(),
              "numpy_rng": rng.bit_generator.state, "torch_rng": generator.get_state(),
              "mean": mean.detach().cpu(), "scale": scale.detach().cpu(),
              "best": best, "bad": bad, "history": history, "epoch": epoch}
        torch.save(ck, type_path / "last.pt")
        if improved:
            torch.save(ck, type_path / "best.pt")
        (type_path / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps({"controller": typ, **row}), flush=True)
        if bad >= cfg["patience"]:
            break
    ck = torch.load(type_path / "best.pt", map_location="cpu", weights_only=False)
    net.cpu().load_state_dict(ck["net"])
    fold(net, ck["mean"], ck["scale"])
    return net, {"train_rows": len(tr), "validation_rows": len(va),
                 "epochs_completed": len(history), "best_val_gap_rmse_m": float(best),
                 "mean": ck["mean"].tolist(), "scale": ck["scale"].tolist(),
                 "steps_per_epoch": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", default="ACC-max")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(min(8, int(__import__("os").getenv("SLURM_CPUS_PER_TASK", "4"))))
    torch.use_deterministic_algorithms(True)
    cfg = load_config("Configs/baselines.toml")["baseline5_cf_stability_mlp"]["train"]
    data = load_learning_data()
    out = repo_root() / "Results/runs/baseline5_cf_stability_mlp"
    model = CFMLP(np.zeros(3, np.float32), np.ones(3, np.float32))
    best_file = out / "best.pt"
    if best_file.exists():
        # Preserve the pre-completion combined checkpoint; it is not used to build the
        # model because the preserved artifact may hold only a subset of controllers.
        backup = out / "best_pre_completion.pt"
        if not backup.exists():
            backup.write_bytes(best_file.read_bytes())
    manifest_file = out / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {
        "architecture": "cf_mlp", "seed": cfg["seed"], "configuration": cfg,
        "objective": "acceleration MSE + normalized gap/speed rollout MSE",
        "normalization": "independent per-type train-only, folded into first layers for replay",
        "test_used_for_selection": False, "controllers": {}}
    manifest.setdefault("controllers", {})
    requested = [t.strip() for t in a.controllers.split(",") if t.strip()]
    for typ in requested:
        if typ not in TYPES:
            raise SystemExit(f"unknown controller {typ}")
    # Load every controller checkpoint that already exists, never retraining it.
    for typ in TYPES:
        type_path = out / typ.lower()
        ck_file = type_path / "best.pt"
        if not ck_file.exists():
            continue
        ck = torch.load(ck_file, map_location="cpu", weights_only=False)
        net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                            nn.Linear(64, 1))
        net.load_state_dict(ck["net"])
        model.nets[TYPES.index(typ)] = fold(net, ck["mean"], ck["scale"]).eval()
        manifest["controllers"].setdefault(typ, {
            "train_rows": None, "validation_rows": None,
            "epochs_completed": len(ck.get("history", [])),
            "best_val_gap_rmse_m": float(ck["best"]),
            "mean": ck["mean"].tolist(), "scale": ck["scale"].tolist(),
            "steps_per_epoch": None, "loaded_existing": True})
        print(json.dumps({"loaded_existing": typ, "best_val_gap_rmse_m": float(ck["best"])}),
              flush=True)
    for typ in requested:
        if typ in manifest["controllers"] and (out / typ.lower() / "best.pt").exists():
            continue
        net, info = train_controller(typ, data, cfg, out, a.device)
        model.nets[TYPES.index(typ)] = net
        manifest["controllers"][typ] = info
        print(json.dumps({"completed": typ, **info}), flush=True)
    missing = [t for t in TYPES if t not in manifest["controllers"]]
    if missing:
        raise SystemExit(f"cannot assemble baseline5; missing controllers: {missing}")
    result = {"architecture": "cf_mlp", "model": model.state_dict(),
              "mean": np.zeros(3, np.float32), "scale": np.ones(3, np.float32),
              "hidden": 64, "manifest": manifest}
    torch.save(result, best_file)
    manifest.update(status="completed")
    manifest_file.write_text(json.dumps(manifest, indent=2, default=str))
    test = data["events"][data["events"].split == "test"]
    pred = replay_events(model, data["pairs"], test)
    pred.to_json(out / "predictions.json", orient="records", indent=2)
    summary, _ = score_available(pred, test)
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"baseline5": summary.get("available"), "n_pairs": len(pred)}, indent=2))


if __name__ == "__main__":
    main()
