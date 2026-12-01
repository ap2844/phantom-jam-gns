"""Margin readout: f_s, f_dv, f_v (analytic input gradient of the MLP, autograd-free) at equilibria a(s*, 0, v) = 0 found per
speed bin on supported states; m = 0.5 f_v^2 - f_dv f_v - f_s (stable iff m >= 0).

Support = the type's TRAIN rows. Speed bins = quantile bins of train speed; the gap search range per bin is the 5-95 %
range of the bin's train gaps (so s* is inside the support); the first sign change (a<0 -> a>=0 as the gap grows) is the
equilibrium. Bins with < min_rows train rows or without a sign change are reported as no-equilibrium (NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phantomjam.stage10.gnet import input_grad


def support_bins(frame: pd.DataFrame, n_bins: int = 8, min_rows: int = 200) -> list:
    v = frame["v"].to_numpy(float)
    g = frame["gap"].to_numpy(float)
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    out = []
    for i in range(len(edges) - 1):
        m = (v >= edges[i]) & ((v < edges[i + 1]) if i < len(edges) - 2 else (v <= edges[i + 1]))
        if m.sum() < min_rows:
            continue
        out.append({"bin": i, "v": float(np.median(v[m])), "gap_lo": float(np.quantile(g[m], 0.05)),
                    "gap_hi": float(np.quantile(g[m], 0.95)), "n": int(m.sum())})
    return out


def support_at_speed(frame: pd.DataFrame, v0: float, min_rows: int = 50):
    """(gap_lo, gap_hi) of train rows within +-1 (then +-2) m/s of v0 or None."""
    v = frame["v"].to_numpy(float)
    g = frame["gap"].to_numpy(float)
    for w in (1.0, 2.0):
        m = np.abs(v - v0) <= w
        if m.sum() >= min_rows:
            return float(np.quantile(g[m], 0.05)), float(np.quantile(g[m], 0.95))
    return None


def equilibrium(bound, v: float, gap_lo: float, gap_hi: float, ngrid: int = 400):
    """Gap s* with a(s*, 0, v) = 0 (first upward sign change) or None."""
    s = np.linspace(gap_lo, gap_hi, ngrid, dtype=np.float32)
    x = np.stack([s, np.zeros_like(s), np.full_like(s, v)], axis=1)
    a = np.asarray(bound(x), float)
    idx = np.where((a[:-1] < 0) & (a[1:] >= 0))[0]
    if not len(idx):
        return None
    i = idx[0]
    t = -a[i] / (a[i + 1] - a[i])
    return float(s[i] + t * (s[i + 1] - s[i]))


def margin_at(bound, v: float, gap_lo: float, gap_hi: float) -> dict | None:
    s = equilibrium(bound, v, gap_lo, gap_hi)
    if s is None:
        return None
    x = np.array([[s, 0.0, v]], np.float32)
    _, dx = input_grad(bound.net, bound.eff, x)
    fs, fdv, fv = (float(dx[0, 0]), float(dx[0, 1]), float(dx[0, 2]))
    return {"s_star": s, "f_s": fs, "f_dv": fdv, "f_v": fv, "margin": 0.5 * fv * fv - fdv * fv - fs}


def margin_rows(bound, bins: list) -> list:
    rows = []
    for b in bins:
        r = margin_at(bound, b["v"], b["gap_lo"], b["gap_hi"])
        base = {"bin": b["bin"], "v": b["v"], "n_support": b["n"]}
        rows.append({**base, **(r or {"s_star": np.nan, "f_s": np.nan, "f_dv": np.nan, "f_v": np.nan, "margin": np.nan})})
    return rows
