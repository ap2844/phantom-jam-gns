"""Stability-margin readout around equilibrium (Docs/model_spec.md section 8).

For a memoryless acceleration law a = mu(s, dv, v) (dv = v_leader - v):

    m = 0.5 f_v^2 - f_dv f_v - f_s        (m < 0: locally unstable)
    G(i w) = (f_dv i w + f_s) / (-w^2 + (f_dv - f_v) i w + f_s)
    peak gain: max |G| over 0 < w < sqrt(-2 m), only where m < 0

Derivatives come from autograd for torch models and in closed form for the IDM. The margin is a
read-out only; it is never in any loss.

    python -m phantomjam.margin --ckpt-dir Results/models/baseline5_cf_stability_mlp \
        --out Results/main_model_early/margin_curves.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq

from .config import load_config, resolve
from .idm import IDMParameters
from .mlp_replay import load_model

SIGN_TOL = 1e-6          # a derivative this close to zero counts as an active sign constraint
CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]


# ---------------------------------------------------------------- margin and gain
def margin(f_s, f_v, f_dv):
    return 0.5 * f_v ** 2 - f_dv * f_v - f_s


def transfer_gain(w, f_s, f_v, f_dv):
    w = np.asarray(w, dtype=float)
    return np.abs((f_dv * 1j * w + f_s) / (-w ** 2 + (f_dv - f_v) * 1j * w + f_s))


def peak_gain(f_s, f_v, f_dv, n_grid=20001):
    """(peak |G|, frequency, cut-off sqrt(-2m)) over 0 < w < sqrt(-2m); NaN triple if m >= 0."""
    m = margin(f_s, f_v, f_dv)
    if not m < 0:
        return float("nan"), float("nan"), float("nan")
    cutoff = float(np.sqrt(-2.0 * m))
    w = np.linspace(0.0, cutoff, n_grid)[1:-1]
    g = transfer_gain(w, f_s, f_v, f_dv)
    i = int(np.argmax(g))
    # polish on the neighbouring interval
    lo, hi = w[max(i - 1, 0)], w[min(i + 1, len(w) - 1)]
    wf = np.linspace(lo, hi, 2001)
    gf = transfer_gain(wf, f_s, f_v, f_dv)
    j = int(np.argmax(gf))
    return float(gf[j]), float(wf[j]), cutoff


# ---------------------------------------------------------------- derivatives
def idm_derivatives(p: IDMParameters, s, dv, v):
    """Closed-form (f_s, f_v, f_dv) of the IDM in the pair convention (dv = v_lead - v), for the
    branch where the desired-gap bracket is positive (always true at dv = 0, v > 0)."""
    a, b, T, s0, v0, d = p.a_mps2, p.b_mps2, p.T_s, p.s0_m, p.v0_mps, p.delta
    root = np.sqrt(a * b)
    sstar = s0 + v * T - v * dv / (2.0 * root)
    f_s = 2.0 * a * sstar ** 2 / s ** 3
    f_dv = a * sstar * v / (root * s ** 2)
    f_v = -d * a * v ** (d - 1.0) / v0 ** d - 2.0 * a * sstar / s ** 2 * (T - dv / (2.0 * root))
    return float(f_s), float(f_v), float(f_dv)


def idm_acceleration(p: IDMParameters, s, dv, v):
    root = np.sqrt(p.a_mps2 * p.b_mps2)
    sstar = p.s0_m + v * p.T_s - v * dv / (2.0 * root)
    return p.a_mps2 * (1.0 - (v / p.v0_mps) ** p.delta - (sstar / s) ** 2)


def torch_derivatives(model, s, dv, v):
    """(f_s, f_v, f_dv) of a torch model taking [gap, dv, v], by autograd, in float64."""
    x = torch.tensor([[s, dv, v]], dtype=torch.float64, requires_grad=True)
    a = model(x).sum()
    g = torch.autograd.grad(a, x)[0][0]
    return float(g[0]), float(g[2]), float(g[1])


def torch_accel(model):
    def fn(s, dv, v):
        with torch.no_grad():
            return float(model(torch.tensor([[s, dv, v]], dtype=torch.float64)).item())
    return fn


# ---------------------------------------------------------------- equilibrium
def find_equilibrium_gap(accel, v, gap_lo, gap_hi):
    """Root of accel(s, 0, v) = 0 in [gap_lo, gap_hi], or None if the band does not bracket one."""
    f_lo, f_hi = accel(gap_lo, 0.0, v), accel(gap_hi, 0.0, v)
    if f_lo == 0.0:
        return gap_lo
    if f_hi == 0.0:
        return gap_hi
    if f_lo * f_hi > 0:
        return None
    return brentq(lambda s: accel(s, 0.0, v), gap_lo, gap_hi, xtol=1e-10, rtol=1e-12)


def readout(derivs, s_e):
    f_s, f_v, f_dv = derivs
    m = margin(f_s, f_v, f_dv)
    pg, w_pk, cutoff = peak_gain(f_s, f_v, f_dv)
    active = [n for n, val in (("f_s", f_s), ("f_v", f_v), ("f_dv", f_dv)) if abs(val) < SIGN_TOL]
    return {"s_e": s_e, "f_s": f_s, "f_v": f_v, "f_dv": f_dv, "m": m, "peak_gain": pg,
            "peak_freq_rad_s": w_pk, "cutoff_rad_s": cutoff,
            "sign_constraint_active": bool(active), "active_terms": "+".join(active)}


# ---------------------------------------------------------------- bins
def speed_bins_for_type(ctype, pairs, stats, width=2.0, min_rows=600):
    """Per speed bin of one type: edges, mean speed, row count, 5th/95th gap percentiles (all rows of
    the type, as in Configs/stats.toml and Results/stats/stats.json). Sparse bins are dropped."""
    gb = stats["gap_band"][ctype]
    rows = pairs[pairs["controller_type"] == ctype]
    out = []
    for name, rec in gb.items():
        if rec["n"] < min_rows:
            continue
        lo, hi = (float(x) for x in name.split("-"))
        sel = rows[(rows["v"] >= lo) & (rows["v"] < hi)]
        out.append({"speed_bin": name, "v_e": float(sel["v"].mean()), "n_rows": int(rec["n"]),
                    "gap_lo": rec["q0.05"], "gap_hi": rec["q0.95"]})
    return out


def margin_curve(accel, derivs_fn, bins):
    recs = []
    for b in bins:
        s_e = find_equilibrium_gap(accel, b["v_e"], b["gap_lo"], b["gap_hi"])
        row = dict(b)
        if s_e is None:
            row.update({"s_e": "no equilibrium in band"})
        else:
            row.update(readout(derivs_fn(s_e, 0.0, b["v_e"]), s_e))
        recs.append(row)
    return recs


def double_model(path):
    model, _ = load_model(path)
    return model.double().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="Results/models/baseline5_cf_stability_mlp")
    ap.add_argument("--out", default="Results/main_model_early/margin_curves.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    stats_cfg = load_config("Configs/stats.toml")
    stats = json.loads(resolve(stats_cfg["paths"]["out"]).read_text())
    pairs = pd.read_parquet(resolve(load_config("Configs/data.toml")["paths"]["pairs"]),
                            columns=["controller_type", "v"])
    sb = stats_cfg["speed_bins"]
    rows = []
    for ctype in CONTROLLER_TYPES:
        bins = speed_bins_for_type(ctype, pairs, stats, sb["width"], sb["min_rows_per_bin"])
        for seed in args.seeds:
            model = double_model(Path(resolve(args.ckpt_dir)) / f"{ctype}_seed_{seed}.pt")
            for rec in margin_curve(torch_accel(model), lambda s, dv, v: torch_derivatives(model, s, dv, v), bins):
                rec.update({"type": ctype, "seed": seed})
                rows.append(rec)
    df = pd.DataFrame(rows)
    lead = ["type", "seed", "speed_bin", "v_e", "s_e", "f_s", "f_v", "f_dv", "m", "peak_gain",
            "peak_freq_rad_s", "cutoff_rad_s", "sign_constraint_active", "active_terms",
            "n_rows", "gap_lo", "gap_hi"]
    df = df[lead]
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
