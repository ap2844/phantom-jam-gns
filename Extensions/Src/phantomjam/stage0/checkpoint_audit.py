"""S3: read all 15 Subhi checkpoints torch-free, verify monotonicity numerically and recompute
best_validation_loss and the stored input statistics from rebuilt data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from phantomjam.stage0 import subhi_data as sd
from phantomjam.stage0.common import CKPT_DIR, SEEDS, TYPES, sha256
from phantomjam.stage0.nets import MonotoneNet
from phantomjam.stage0.ptload import load_pt

STATE_KEYS = ["input_mean", "input_std", "layer1.raw_weight", "layer1.bias", "layer2.raw_weight",
              "layer2.bias", "output_layer.raw_weight", "output_layer.bias"]


def load_all_checkpoints() -> dict:
    return {(c, s): load_pt(CKPT_DIR / f"{c}_seed_{s}.pt") for c in TYPES for s in SEEDS}


def support_grid(train: pd.DataFrame, n=(13, 9, 13)) -> np.ndarray:
    """Grid over the 1st-99th percentile box of the controller's training inputs (gap, dv, v)."""
    axes = []
    for col, k in zip(sd.INPUT_COLUMNS, n):
        lo, hi = np.percentile(train[col].to_numpy(float), [1, 99])
        axes.append(np.linspace(lo, hi, k))
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return g


def sign_check(ck: dict, grid: np.ndarray) -> dict:
    """Analytic and finite-difference derivative signs in float64 on `grid`."""
    net = MonotoneNet(ck["model_state_dict"], dtype=np.float64)
    jac = net.jacobian(grid)
    out = {"n_grid": int(len(grid))}
    fd = np.zeros_like(jac)
    for j in range(3):
        h = 1e-4 * float(net.std[j])
        up, dn = grid.copy(), grid.copy()
        up[:, j] += h
        dn[:, j] -= h
        fd[:, j] = (net(up) - net(dn)) / (2 * h)
    names = ("f_s", "f_dv", "f_v")
    for j, nm in enumerate(names):
        sign = 1.0 if j < 2 else -1.0
        out[f"{nm}_analytic_min_signed"] = float((sign * jac[:, j]).min())   # >= 0 required
        out[f"{nm}_fd_min_signed"] = float((sign * fd[:, j]).min())
        out[f"{nm}_violations_analytic"] = int(((sign * jac[:, j]) < 0).sum())
        out[f"{nm}_violations_fd"] = int(((sign * fd[:, j]) < -1e-9).sum())
        out[f"{nm}_analytic_vs_fd_max_abs"] = float(np.abs(jac[:, j] - fd[:, j]).max())
    out["signs_ok"] = bool(all(out[f"{n}_violations_analytic"] == 0 and out[f"{n}_violations_fd"] == 0
                               for n in names))
    return out


def audit(pairs: pd.DataFrame, datasets: dict | None = None) -> dict:
    datasets = datasets or sd.build_datasets(pairs)
    cks = load_all_checkpoints()
    rows = []
    for (c, s), ck in cks.items():
        state = ck["model_state_dict"]
        keys = list(state.keys())
        hist = ck["history"]
        vt = np.array([h["val_total"] for h in hist])
        best_epoch = int(np.argmin(vt)) + 1
        net = MonotoneNet(state)
        ds = datasets[c]
        mean_diff = float(np.abs(np.asarray(ck["input_mean"], np.float64) - ds.input_mean).max())
        std_diff = float(np.abs(np.asarray(ck["input_std"], np.float64) - ds.input_std).max())
        state_mean_eq = bool(np.array_equal(state["input_mean"], ck["input_mean"])
                             and np.array_equal(state["input_std"], ck["input_std"]))
        acc, roll, n_seg, n_val = sd.validation_losses(net, ds, ck["input_std"])
        total = acc + roll
        stored = float(ck["best_validation_loss"])
        stored_hist_best = float(vt.min())
        r = {
            "controller_type": c, "seed": s, "stored_controller_type": ck["controller_type"],
            "stored_seed": int(ck["seed"]), "file_sha256": sha256(CKPT_DIR / f"{c}_seed_{s}.pt"),
            "state_keys": keys, "keys_ok": keys == STATE_KEYS,
            "has_raw_weight_keys": all(f"{l}.raw_weight" in state for l in ("layer1", "layer2", "output_layer")),
            "shapes": {k: list(np.asarray(v).shape) for k, v in state.items()},
            "dtypes": {k: str(np.asarray(v).dtype) for k, v in state.items()},
            "n_trainable_params": net.n_params,
            "input_mean_stored": np.asarray(ck["input_mean"], float).tolist(),
            "input_std_stored": np.asarray(ck["input_std"], float).tolist(),
            "input_mean_recomputed": ds.input_mean.astype(float).tolist(),
            "input_std_recomputed": ds.input_std.astype(float).tolist(),
            "input_stats_max_abs_diff": max(mean_diff, std_diff),
            "state_buffers_equal_top_level_stats": state_mean_eq,
            "history_len": len(hist), "best_epoch": best_epoch,
            "stored_best_validation_loss": stored,
            "history_min_val_total": stored_hist_best,
            "stored_equals_history_min": bool(abs(stored - stored_hist_best) <= 1e-12 * max(1, abs(stored))),
            "recomputed_val_acc": acc, "recomputed_val_rollout": roll, "recomputed_val_total": total,
            "history_val_acc_at_best": float(hist[best_epoch - 1]["val_acc"]),
            "history_val_rollout_at_best": float(hist[best_epoch - 1]["val_rollout"]),
            "val_total_rel_error": float(abs(total - stored) / abs(stored)),
            "val_acc_rel_error": float(abs(acc - hist[best_epoch - 1]["val_acc"]) / hist[best_epoch - 1]["val_acc"]),
            "val_rollout_rel_error": float(abs(roll - hist[best_epoch - 1]["val_rollout"])
                                           / hist[best_epoch - 1]["val_rollout"]),
            "n_validation_rows": n_val, "n_rollout_segments": n_seg,
            "validation_source": ds.validation_source,
            "n_train_rows": int(len(ds.train)), "n_buffer_rows": int(len(ds.buffer)),
        }
        r["sign_check"] = sign_check(ck, support_grid(ds.train))
        rows.append(r)
    worst = max(rows, key=lambda r: r["val_total_rel_error"])
    summary = {
        "n_checkpoints": len(rows),
        "all_param_counts_4481": all(r["n_trainable_params"] == 4481 for r in rows),
        "all_have_raw_weight_keys": all(r["has_raw_weight_keys"] for r in rows),
        "all_signs_ok": all(r["sign_check"]["signs_ok"] for r in rows),
        "max_val_total_rel_error": worst["val_total_rel_error"],
        "max_val_total_rel_error_checkpoint": f"{worst['controller_type']}_seed_{worst['seed']}",
        "max_input_stats_abs_diff": max(r["input_stats_max_abs_diff"] for r in rows),
        "all_stored_equals_history_min": all(r["stored_equals_history_min"] for r in rows),
        "agreement_threshold_rel": 1e-4,
        "agreement_ok": worst["val_total_rel_error"] <= 1e-4,
        "note": ("Recomputed in float32 numpy from the rebuilt pair table with Subhi's split, "
                 "normalisation and validation objective (acc MSE over all validation rows + "
                 "rollout loss on <=256 fixed segments; weights 1.0/1.0 from Configs/baselines.toml)."),
    }
    return {"summary": summary, "checkpoints": rows}
