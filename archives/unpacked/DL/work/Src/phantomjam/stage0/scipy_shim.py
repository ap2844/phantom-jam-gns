"""numpy-only ports of the scipy functions used by the frozen torch-free modules.

Ports follow scipy 1.18.1 source (scipy/signal/_savitzky_golay.py, scipy/integrate/_quadrature.py):
  * savgol_filter, mode='interp' (the default), 1-D input.
  * cumulative_trapezoid(y, dx=..., initial=0.0), 1-D input.
  * rankdata(a) with method='average' (finite input; NaN input is rejected, not propagated).
install() only registers the stand-ins when the real scipy submodule cannot be imported.
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pandas as pd


def savgol_coeffs(window_length, polyorder, deriv=0, delta=1.0):
    halflen, rem = divmod(window_length, 2)
    pos = halflen - 0.5 if rem == 0 else halflen
    x = np.arange(-pos, window_length - pos, dtype=np.float64)[::-1]  # conv order
    order = np.arange(polyorder + 1, dtype=np.float64).reshape(-1, 1)
    a = x ** order
    y = np.zeros(polyorder + 1, dtype=np.float64)
    y[deriv] = float(math.factorial(deriv)) / (delta ** deriv)
    coeffs, _, _, _ = np.linalg.lstsq(a, y, rcond=None)
    return coeffs


def _fit_edge(x, w0, w1, i0, i1, polyorder, deriv, delta, y):
    p = np.polyfit(np.arange(0, w1 - w0, dtype=x.dtype), x[w0:w1], polyorder)
    if deriv > 0:
        p = np.polyder(p, deriv)
    i = np.arange(i0 - w0, i1 - w0, dtype=p.dtype)
    y[i0:i1] = np.polyval(p, i) / (delta ** deriv)


def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode="interp",
                  cval=0.0):
    if mode != "interp":
        raise NotImplementedError("shim supports mode='interp' only")
    x = np.asarray(x)
    if x.ndim != 1:
        raise NotImplementedError("shim supports 1-D input only")
    if x.dtype != np.float64 and x.dtype != np.float32:
        x = x.astype(np.float64)
    if window_length % 2 == 0 and False:
        raise ValueError
    if window_length > x.size:
        raise ValueError("window_length must be less than or equal to the size of x")
    coeffs = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
    y = np.convolve(x, coeffs, mode="same").astype(x.dtype, copy=False)
    halflen = window_length // 2
    n = x.size
    _fit_edge(x, 0, window_length, 0, halflen, polyorder, deriv, delta, y)
    _fit_edge(x, n - window_length, n, n - halflen, n, polyorder, deriv, delta, y)
    return y


def cumulative_trapezoid(y, x=None, dx=1.0, axis=-1, initial=None):
    y = np.asarray(y)
    if x is not None or y.ndim != 1:
        raise NotImplementedError("shim supports 1-D y with dx only")
    res = np.cumsum(dx * (y[1:] + y[:-1]) / 2.0)
    if initial is not None:
        res = np.concatenate([np.array([initial], dtype=res.dtype), res])
    return res


def rankdata(a, method="average"):
    if method != "average":
        raise NotImplementedError
    a = np.asarray(a, dtype=float).ravel()
    if np.isnan(a).any():
        raise ValueError("shim rankdata rejects NaN input")
    return pd.Series(a).rank(method="average").to_numpy(dtype=float)


def welch(*args, **kwargs):  # pragma: no cover - only audit_campaign imports it
    raise NotImplementedError("welch is not available in the scipy shim")


def _needs_shim(name: str) -> bool:
    try:
        __import__(name)
        return False
    except Exception:
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            if k != "scipy":
                sys.modules.pop(k, None)
        return True


def install() -> list[str]:
    installed = []
    plan = {"scipy.signal": {"savgol_filter": savgol_filter, "welch": welch},
            "scipy.integrate": {"cumulative_trapezoid": cumulative_trapezoid},
            "scipy.stats": {"rankdata": rankdata}}
    for name, attrs in plan.items():
        if getattr(sys.modules.get(name), "__stage0_shim__", False):
            continue
        if _needs_shim(name):
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            m.__stage0_shim__ = True
            sys.modules[name] = m
            installed.append(name)
    return installed
