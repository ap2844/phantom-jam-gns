"""Gap barrier on the rollout loss for the plain MLP (the GRU has it built in, see gru.py).

barrier = mean over scored steps (k >= warmup) and segments of relu(s_min - gap_sim)^2 / std_gap^2,
gap_sim = x_lead - x of the SIMULATED follower after step k. Total rollout loss = stage1 rollout loss + w * barrier.
It penalises simulated near-collisions only; gaps larger than s_min and genuine amplification are not penalised.
w == 0 is NOT routed through this module (registry returns the unchanged stage2 MLPModel): bit-identical to stage2.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage2.nets import MLPModel
from phantomjam.stage3.gru import barrier_terms


def mlp_rollout_barrier(net, eff, seg, dt, horizon, warmup, w, smin, geff=None, scale=1.0):
    """Copy of stage1.losses.rollout_loss (same ops/order) plus the barrier. Returns (total, roll, barrier)."""
    dtype = net.dtype
    XT, VT, XL, VL = (np.ascontiguousarray(seg[i], dtype=dtype) for i in range(4))
    if XT.shape[0] < horizon + 1:
        raise ValueError("segments shorter than horizon+1")
    n = XT.shape[1]
    dtf, zero = dtype.type(dt), dtype.type(0)
    gs, ss = dtype.type(float(net.std[0])), dtype.type(float(net.std[2]))
    TG = XL - XT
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
    GAP = np.empty((max(nsc, 0), n), dtype)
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
            GAP[k - warmup] = XL[k + 1] - x
    roll = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
    viol, bar = barrier_terms(GAP, smin, gs, dtype)
    total = roll + w * bar
    if not grad:
        return total, roll, bar
    N = dtype.type(nsc * n)
    cv = dtype.type(scale) / (ss * N)
    cx = -dtype.type(scale) / (gs * N)
    cb = dtype.type(2.0 * scale * w) / (gs * gs * N)
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    for k in range(horizon - 1, -1, -1):
        gx, gv = carry_x, carry_v
        if k >= warmup:
            gx = gx + cx * EG[k - warmup] + cb * viol[k - warmup]
            gv = gv + cv * EV[k - warmup]
        gv = gv + dtf * gx
        gu = gv * MASK[k]
        da = dtf * gu
        dx, dp1, dp2 = net.backward_x(eff, H1[k], H2[k], da)
        net.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], da, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    return total, roll, bar


class BarrierMLPModel(MLPModel):
    """Stage-2 MLPModel whose rollout loss carries the gap barrier (w > 0). acc loss/params/replay unchanged."""

    def __init__(self, variant, mean, std, dtype=np.float32, gap_barrier_weight=1.0, gap_barrier_smin=2.0, **kw):
        super().__init__(variant, mean, std, dtype)
        self.gap_barrier_weight, self.gap_barrier_smin = float(gap_barrier_weight), float(gap_barrier_smin)
        self.last_terms = None

    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        total, roll, bar = mlp_rollout_barrier(self.net, eff, seg[:4], dt, horizon, warmup, self.gap_barrier_weight,
                                               self.gap_barrier_smin, geff, scale)
        self.last_terms = (roll, bar)
        return total

    def meta(self):
        return {**super().meta(), "gap_barrier_weight": self.gap_barrier_weight, "gap_barrier_smin": self.gap_barrier_smin}

