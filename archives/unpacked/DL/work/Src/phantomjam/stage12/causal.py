"""E1: causal (one-sided) Savitzky-Golay acceleration target.

The frozen pair table stores a = centred SG derivative (window 11, order 2) of the follower speed computed on the WHOLE raw file
(before gap / consistency row selection). The causal column uses the same span and order but only samples t-10 .. t: the LS quadratic
on the last 11 samples, derivative at the last point. Inputs (gap, dv, v) of the table are raw, so only `a` changes.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401  (scipy shim)
from phantomjam.config import load_config, resolve
from phantomjam.stage0.common import WORK

DT = 0.1
CACHE = WORK / "Results" / "stage12" / "_cache"


def causal_coeffs(window: int = 11, order: int = 2, dt: float = DT) -> np.ndarray:
    """Weights c (time order, oldest first) with a[t] = sum_j c[j] v[t-window+1+j]: derivative at the last point of the LS poly."""
    x = np.arange(-(window - 1), 1, dtype=np.float64)
    A = np.vander(x, order + 1, increasing=True)
    return np.linalg.pinv(A)[1] / dt


def causal_sg(v, window: int = 11, order: int = 2, dt: float = DT) -> np.ndarray:
    """One-sided SG first derivative. Samples < window-1: expanding window (order min(order, n-1)); sample 0 copies sample 1."""
    v = np.asarray(v, dtype=np.float64)
    n = len(v)
    if n < 3:
        raise ValueError("need >= 3 samples")
    a = np.empty(n)
    c = causal_coeffs(window, order, dt)
    if n >= window:
        a[window - 1:] = np.correlate(v, c, mode="valid")
    for i in range(1, min(window - 1, n)):
        k = i + 1
        if k == 2:
            a[i] = (v[1] - v[0]) / dt
        else:
            xs = np.arange(-(k - 1), 1, dtype=np.float64)
            p = np.polyfit(xs, v[:k], min(order, k - 1))
            a[i] = np.polyval(np.polyder(p), 0.0) / dt
    a[0] = a[1]
    return a


def centred_sg(v, window: int = 11, order: int = 2, dt: float = DT) -> np.ndarray:
    from scipy.signal import savgol_filter
    return savgol_filter(np.asarray(v, dtype=np.float64), window, order, deriv=1, delta=dt)


def build_causal_a(pairs: pd.DataFrame, raw_dir=None) -> tuple[np.ndarray, dict]:
    """Causal `a` aligned to the rows of `pairs`, recomputed from the raw files + the centred self-check against pairs['a']."""
    from phantomjam.load_openacc import platoon_files, read_platoon
    cfg = load_config("Configs/data.toml")
    sg = cfg["savgol"]
    w, o = int(sg["window"]), int(sg["polyorder"])
    raw = Path(raw_dir) if raw_dir else resolve(cfg["paths"]["raw_dir"])
    files = pairs["file"].astype(str).to_numpy()
    pos = pairs["position"].to_numpy()
    t = pairs["t"].to_numpy(float)
    a_c = np.full(len(pairs), np.nan)
    max_diff, n_edge = 0.0, 0
    for f in platoon_files(raw):
        _, df = read_platoon(f)
        t0 = float(df["Time"].iloc[0])
        for p in range(2, 6):
            idx = np.flatnonzero((files == f.name) & (pos == p))
            if not len(idx):
                continue
            v = df[f"Speed{p}"].to_numpy(float)
            ac, ace = causal_sg(v, w, o, DT), centred_sg(v, w, o, DT)
            i = np.rint((t[idx] - t0) / DT).astype(int)
            if np.abs(t[idx] - (t0 + i * DT)).max() > 1e-6 or i.min() < 0 or i.max() >= len(v):
                raise ValueError(f"{f.name} position {p}: pair times are not on the raw grid")
            a_c[idx] = ac[i]
            max_diff = max(max_diff, float(np.abs(ace[i] - pairs["a"].to_numpy(float)[idx]).max()))
            n_edge += int((i < w - 1).sum())
    if not np.isfinite(a_c).all():
        raise ValueError("causal a missing for some pair rows")
    info = {"centred_selfcheck_max_abs_diff": max_diff, "rows_in_expanding_window": n_edge, "window": w, "order": o,
            "mean_abs_diff_causal_vs_centred": float(np.mean(np.abs(a_c - pairs["a"].to_numpy(float)))),
            "corr_causal_centred": float(np.corrcoef(a_c, pairs["a"].to_numpy(float))[0, 1])}
    if max_diff > 1e-6:
        raise ValueError(f"centred self-check failed: max |a_centred(recomputed) - a(stored)| = {max_diff:.3e}")
    return a_c, info


def causal_a_cached(pairs: pd.DataFrame, cache_dir=None) -> np.ndarray:
    """Process-safe cache (atomic rename) of the causal column; the key is the pair-table row count + first/last t."""
    cache = Path(cache_dir) if cache_dir else CACHE
    key = f"a_causal_{len(pairs)}_{pairs['t'].iloc[0]:.1f}_{pairs['t'].iloc[-1]:.1f}.npy"
    path = cache / key
    if path.exists():
        a = np.load(path)
        if len(a) == len(pairs):
            return a
    a, info = build_causal_a(pairs)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / f"{key}.{os.getpid()}.tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, path)
    (cache / (key + ".info.json")).write_text(__import__("json").dumps(info, indent=1), encoding="utf-8")
    return a


def causal_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs.copy()
    out["a"] = causal_a_cached(pairs)
    return out


def causal_inputs():
    """(pairs for replay = ORIGINAL, events, frame with causal `a` and base split) as stage4 folds.load_inputs()."""
    from phantomjam.stage4 import folds as F
    pairs, events, frame = F.load_inputs()
    frame = frame.copy()
    frame["a"] = causal_a_cached(pairs)
    return pairs, events, frame
