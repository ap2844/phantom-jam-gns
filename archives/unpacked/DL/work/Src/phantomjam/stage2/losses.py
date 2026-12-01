"""Acceleration and rollout losses (analytic gradients, BPTT) for the lag and history models.

Loss definitions are Stage 1's (stage1.losses): acc = MSE; rollout = 0.5*(mean speed err^2 + mean gap err^2),
errors scaled by input_std[2] / input_std[0], scored for k >= warmup, clamp gradient pass-through where u >= 0.

Lag:  a_k = g a_{k-1} + (1-g) f(x_k), g = sigmoid(rho). geff["rho"] holds dL/dg (gamma); Model.param_grads
      converts to dL/drho. One-step acc loss predicts a_t from the RECORDED a_{t-1}. Rollout state a_{-1} is a
      recorded value (see LagModel.lag_init); afterwards a is the simulated recursion (gradient flows through g).
History: input = last L samples [gap, dv, v] (current sample last), standardised; during a rollout the first
      L-1 window samples are RECORDED (segment prehistory) and later ones are the SIMULATED states.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1.nets import AccNet


# ---------------------------------------------------------------------------------------------- lag
def lag_acc_loss(model, eff: dict, batch, geff: dict | None = None, scale: float = 1.0) -> float:
    X, y, ap = batch
    net, dtype = model.net, model.dtype
    g = eff["gamma"]
    if geff is None:
        u = net.forward(eff, X)
        return float(np.mean((g * ap + (dtype.type(1) - g) * u - y) ** 2))
    u, cache = net.forward(eff, X, cache=True)
    diff = g * ap + (dtype.type(1) - g) * u - y
    loss = float(np.mean(diff * diff))
    dpred = diff * dtype.type(2.0 * scale / len(diff))
    net.backward(eff, cache, dpred * (dtype.type(1) - g), geff)
    geff["rho"] += np.sum(dpred * (ap - u))
    return loss


def lag_rollout_loss(model, eff: dict, seg: np.ndarray, dt: float = 0.1, horizon: int = 80, warmup: int = 30,
                     geff: dict | None = None, scale: float = 1.0) -> float:
    net, dtype = model.net, model.dtype
    o = model.prehist
    if seg.shape[1] < o + horizon + 1:
        raise ValueError("segments shorter than prehist+horizon+1")
    a_prev = np.ascontiguousarray(seg[4, o - 1] if model.lag_init == "prev" else seg[4, o], dtype=dtype)
    XT, VT, XL, VL = (np.ascontiguousarray(seg[i, o:o + horizon + 1], dtype=dtype) for i in range(4))
    n = XT.shape[1]
    dtf, zero = dtype.type(dt), dtype.type(0)
    gs, ss = dtype.type(float(net.std[0])), dtype.type(float(net.std[2]))
    TG = XL - XT
    m0, m1, m2 = net.mean
    s0, s1, s2 = net.std
    W1T, W2T, w3, b1, b2, b3 = eff["W1T"], eff["W2T"], eff["w3"], eff["b1"], eff["b2"], eff["b3"][0]
    gam = eff["gamma"]
    omg = dtype.type(1) - gam
    grad = geff is not None
    nsc = horizon - warmup
    if grad:
        Z = np.empty((horizon, n, 3), dtype)
        H1 = np.empty((horizon, n, 64), dtype)
        H2 = np.empty((horizon, n, 64), dtype)
        MASK = np.empty((horizon, n), dtype)
        AP = np.empty((horizon, n), dtype)
        U = np.empty((horizon, n), dtype)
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
        u = h2 @ w3 + b3
        a = gam * a_prev + omg * u
        pre = v + dtf * a
        if grad:
            H1[k], H2[k], AP[k], U[k] = h1, h2, a_prev, u
            MASK[k] = pre >= zero
        a_prev = a
        v = np.maximum(pre, zero)
        x = x + dtf * v
        if k >= warmup:
            EV[k - warmup] = (v - VT[k + 1]) / ss
            EG[k - warmup] = ((XL[k + 1] - x) - TG[k + 1]) / gs
    loss = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
    if not grad:
        return loss
    N = dtype.type(nsc * n)
    cv = dtype.type(scale) / (ss * N)
    cx = -dtype.type(scale) / (gs * N)
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    carry_a = np.zeros(n, dtype)
    gg = dtype.type(0)
    for k in range(horizon - 1, -1, -1):
        gx, gv = carry_x, carry_v
        if k >= warmup:
            gx = gx + cx * EG[k - warmup]
            gv = gv + cv * EV[k - warmup]
        gv = gv + dtf * gx
        gu = gv * MASK[k]
        da = dtf * gu + carry_a                      # total dL/da_k (direct + via later a recursion)
        du = omg * da
        gg = gg + np.sum(da * (AP[k] - U[k]))
        carry_a = gam * da
        dx, dp1, dp2 = net.backward_x(eff, H1[k], H2[k], du)
        net.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], du, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    geff["rho"] += gg
    return loss


# ---------------------------------------------------------------------------------------------- history
def hist_acc_loss(model, eff: dict, batch, geff: dict | None = None, scale: float = 1.0) -> float:
    win, y = batch                                     # win (n, L, 3) raw [gap, dv, v], current sample last
    dtype = model.dtype
    z = model.window_z(win)
    if geff is None:
        return float(np.mean((model.forward(eff, z) - y) ** 2))
    a, cache = model.forward(eff, z, cache=True)
    diff = a - y
    loss = float(np.mean(diff * diff))
    da = diff * dtype.type(2.0 * scale / len(diff))
    model.backward(eff, cache, da, geff)
    return loss


def hist_rollout_loss(model, eff: dict, seg: np.ndarray, dt: float = 0.1, horizon: int = 80, warmup: int = 30,
                      geff: dict | None = None, scale: float = 1.0) -> float:
    dtype, L = model.dtype, model.L
    P = L - 1
    T = P + horizon + 1
    if seg.shape[1] < T:
        raise ValueError("segments shorter than (L-1)+horizon+1")
    XT, VT, XL, VL = (np.ascontiguousarray(seg[i, :T], dtype=dtype) for i in range(4))
    n = XT.shape[1]
    dtf, zero = dtype.type(dt), dtype.type(0)
    gs, ss = dtype.type(float(model.std[0])), dtype.type(float(model.std[2]))
    TG = XL - XT
    m0, m1, m2 = model.mean
    s0, s1, s2 = model.std
    W1T, W2T, w3, b1, b2, b3 = eff["W1T"], eff["W2T"], eff["w3"], eff["b1"], eff["b2"], eff["b3"][0]
    hid = model.hidden
    grad = geff is not None
    nsc = horizon - warmup
    Zs = np.zeros((n, T, 3), dtype)                     # standardised [gap, dv, v] of recorded then simulated samples
    Zs[:, :P, 0] = ((XL[:P] - XT[:P]).T - m0) / s0
    Zs[:, :P, 1] = ((VL[:P] - VT[:P]).T - m1) / s1
    Zs[:, :P, 2] = (VT[:P].T - m2) / s2
    if grad:
        H1 = np.empty((horizon, n, hid), dtype)
        H2 = np.empty((horizon, n, hid), dtype)
        MASK = np.empty((horizon, n), dtype)
    EV = np.empty((max(nsc, 0), n), dtype)
    EG = np.empty((max(nsc, 0), n), dtype)
    x, v = XT[P].copy(), VT[P].copy()
    for k in range(horizon):
        r = P + k
        Zs[:, r, 0] = ((XL[r] - x) - m0) / s0
        Zs[:, r, 1] = ((VL[r] - v) - m1) / s1
        Zs[:, r, 2] = (v - m2) / s2
        win = Zs[:, k:k + L].reshape(n, 3 * L)
        h1 = np.tanh(win @ W1T + b1)
        h2 = np.tanh(h1 @ W2T + b2)
        a = h2 @ w3 + b3
        pre = v + dtf * a
        if grad:
            H1[k], H2[k] = h1, h2
            MASK[k] = pre >= zero
        v = np.maximum(pre, zero)
        x = x + dtf * v
        if k >= warmup:
            EV[k - warmup] = (v - VT[r + 1]) / ss
            EG[k - warmup] = ((XL[r + 1] - x) - TG[r + 1]) / gs
    loss = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
    if not grad:
        return loss
    N = dtype.type(nsc * n)
    cv = dtype.type(scale) / (ss * N)
    cx = -dtype.type(scale) / (gs * N)
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    dZs = np.zeros((n, T, 3), dtype)                    # window-input gradients deposited by later steps
    for k in range(horizon - 1, -1, -1):
        gx, gv = carry_x, carry_v
        if k >= warmup:
            gx = gx + cx * EG[k - warmup]
            gv = gv + cv * EV[k - warmup]
        if k + 1 < horizon:                              # state k+1 is also an input of steps k+1 .. k+L-1
            row = P + k + 1
            gx = gx - dZs[:, row, 0] / s0
            gv = gv - dZs[:, row, 1] / s1 + dZs[:, row, 2] / s2
        gv = gv + dtf * gx
        gu = gv * MASK[k]
        da = dtf * gu
        dp2 = (da[:, None] * w3) * (1 - H2[k] * H2[k])
        dp1 = (dp2 @ eff["W2"]) * (1 - H1[k] * H1[k])
        dwin = dp1 @ eff["W1"]
        dZs[:, k:k + L] += dwin.reshape(n, L, 3)
        win = Zs[:, k:k + L].reshape(n, 3 * L)
        AccNet.accumulate_weight_grads(geff, win, H1[k], H2[k], da, dp1, dp2)
        carry_x = gx
        carry_v = gu
    return loss
