"""Acceleration MSE and rollout loss with analytic gradients (BPTT through semi-implicit Euler).

rollout loss (Subhi): H transitions  gap=x_lead[k]-x, dv=v_lead[k]-v, a=f(gap,dv,v),
  v <- clamp(v + dt a, 0);  x <- x + dt v;  scored for k >= warmup:
  L = 0.5 * ( mean(((v-v_true)/std_v)^2) + mean(((gap-gap_true)/std_gap)^2) ),
  std_v = input_std[2], std_gap = input_std[0]. Defaults H=80, warmup=30 (81 samples per segment).
Clamp gradient follows torch: pass-through where v + dt a >= 0, zero otherwise.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1.nets import AccNet


def acc_loss(net: AccNet, eff: dict, X, y, geff: dict | None = None, scale: float = 1.0) -> float:
    """MSE of acceleration; if geff given, accumulates scale * dMSE/dparams (effective space)."""
    if geff is None:
        a = net.forward(eff, X)
        return float(np.mean((a - y) ** 2))
    a, cache = net.forward(eff, X, cache=True)
    diff = a - y
    loss = float(np.mean(diff * diff))
    da = diff * net.dtype.type(2.0 * scale / len(diff))
    net.backward(eff, cache, da, geff)
    return loss


def rollout_loss(net: AccNet, eff: dict, seg: np.ndarray, input_std, dt: float = 0.1, horizon: int = 80,
                 warmup: int = 30, geff: dict | None = None, scale: float = 1.0) -> float:
    """seg: (4, horizon+1, n) rows x, v, x_lead, v_lead. Accumulates scale * dL/dparams into geff if given."""
    dtype = net.dtype
    XT, VT, XL, VL = (np.ascontiguousarray(seg[i], dtype=dtype) for i in range(4))
    if XT.shape[0] < horizon + 1:
        raise ValueError("segments shorter than horizon+1")
    n = XT.shape[1]
    dtf = dtype.type(dt)
    zero = dtype.type(0)
    gs, ss = dtype.type(float(input_std[0])), dtype.type(float(input_std[2]))
    TG = XL - XT                                     # true gap (computed like Subhi: x_lead - x_true)
    m0, m1, m2 = net.mean
    s0, s1, s2 = net.std
    W1T, W2T, w3, b1, b2, b3 = eff["W1T"], eff["W2T"], eff["w3"], eff["b1"], eff["b2"], eff["b3"][0]
    grad = geff is not None
    nsc = horizon - warmup
    if grad:
        Z = np.empty((horizon, n, 3), dtype)
        H1 = np.empty((horizon, n, 64), dtype)
        H2 = np.empty((horizon, n, 64), dtype)
        MASK = np.empty((horizon, n), dtype)
    EV = np.empty((max(nsc, 0), n), dtype)
    EG = np.empty((max(nsc, 0), n), dtype)
    x, v = XT[0].copy(), VT[0].copy()
    for k in range(horizon):
        z = np.empty((n, 3), dtype) if not grad else Z[k]
        z[:, 0] = ((XL[k] - x) - m0) / s0
        z[:, 1] = ((VL[k] - v) - m1) / s1
        z[:, 2] = -((v - m2) / s2)
        h1 = np.tanh(z @ W1T + b1)
        h2 = np.tanh(h1 @ W2T + b2)
        a = h2 @ w3 + b3
        u = v + dtf * a
        if grad:
            H1[k], H2[k] = h1, h2
            MASK[k] = u >= zero
        v = np.maximum(u, zero)
        x = x + dtf * v
        if k >= warmup:
            EV[k - warmup] = (v - VT[k + 1]) / ss
            EG[k - warmup] = ((XL[k + 1] - x) - TG[k + 1]) / gs
    loss = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
    if not grad:
        return loss

    N = dtype.type(nsc * n)
    cv = dtype.type(scale) / (ss * N)               # dL/dv_{k+1} = scale * ev / (ss N)   (0.5 * 2)
    cx = -dtype.type(scale) / (gs * N)              # dL/dx_{k+1} = -scale * eg / (gs N)
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    for k in range(horizon - 1, -1, -1):
        gx, gv = carry_x, carry_v
        if k >= warmup:
            gx = gx + cx * EG[k - warmup]
            gv = gv + cv * EV[k - warmup]
        gv = gv + dtf * gx                           # x_{k+1} = x_k + dt v_{k+1}
        gu = gv * MASK[k]                            # clamp: pass-through where u >= 0
        da = dtf * gu
        dx, dp1, dp2 = net.backward_x(eff, H1[k], H2[k], da)
        # weight gradients accumulated per step: keeps the working set in cache (memory-bound otherwise)
        net.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], da, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    return loss


def validation_losses(net: AccNet, eff: dict, Xv, yv, seg_v, input_std, dt=0.1, horizon=80, warmup=30):
    """(acc_val over ALL validation rows in 8192-row blocks, rollout_val on the fixed segments)."""
    pred = np.concatenate([net.forward(eff, Xv[s:s + 8192]) for s in range(0, len(Xv), 8192)])
    acc = float(np.mean((pred - yv) ** 2, dtype=net.dtype))
    return acc, rollout_loss(net, eff, seg_v, input_std, dt, horizon, warmup)
