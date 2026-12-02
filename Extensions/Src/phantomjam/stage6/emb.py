"""V-emb: per-controller-type unconstrained tanh MLP with input [z_gap, z_dv, -z_v (type-level standardised), one-hot(vehicle)(4)]
-> 64 -> 64 -> 1, hand-written backprop (same conventions as stage1.nets / stage1.losses).

Parameters 7*64+64 + 64*64+64 + 64+1 = 4737. Init: torch Linear default U(-1/sqrt(fan_in), +1/sqrt(fan_in)), draw order
W1, W2, W3, b1, b2, b3 (float64 U(0,1) then cast), generator seeded like stage1 (different salt-free shapes).
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1.nets import AccNet
from phantomjam.stage6.common import N_VEH

IN_DIM = 3 + N_VEH
SHAPES = {"W1": (64, IN_DIM), "b1": (64,), "W2": (64, 64), "b2": (64,), "W3": (1, 64), "b3": (1,)}
KEYS = tuple(SHAPES)
FAN_IN = {"W1": IN_DIM, "b1": IN_DIM, "W2": 64, "b2": 64, "W3": 64, "b3": 64}
N_PARAMS = sum(int(np.prod(s)) for s in SHAPES.values())


class EmbNet:
    variant = "emb"

    def __init__(self, mean, std, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        self.mean = np.asarray(mean, dtype=self.dtype).reshape(3)
        self.std = np.asarray(std, dtype=self.dtype).reshape(3)
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")
        self.eye = np.eye(N_VEH, dtype=self.dtype)

    def init_params(self, seed: int) -> dict:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x6E3B]))
        u = {k: rng.random(SHAPES[k]) for k in ("W1", "W2", "W3", "b1", "b2", "b3")}
        return {k: np.ascontiguousarray((2 * u[k] - 1) / np.sqrt(FAN_IN[k]), dtype=self.dtype) for k in KEYS}

    def zeros_like_params(self) -> dict:
        return {k: np.zeros(SHAPES[k], dtype=self.dtype) for k in KEYS}

    def effective(self, params: dict) -> dict:
        e = dict(params)
        e["W1T"], e["W2T"] = np.ascontiguousarray(e["W1"].T), np.ascontiguousarray(e["W2"].T)
        e["w3"] = np.ascontiguousarray(e["W3"][0])
        return e

    @staticmethod
    def param_grads(params: dict, geff: dict) -> dict:
        return {k: geff[k] for k in KEYS}

    def transform(self, x, veh) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        z = np.empty(x.shape[:-1] + (IN_DIM,), self.dtype)
        z[..., :3] = (x - self.mean) / self.std
        z[..., 2] *= -1
        z[..., 3:] = self.eye[np.asarray(veh, dtype=np.int64)]
        return z

    def forward(self, eff: dict, x, veh, cache: bool = False):
        z = self.transform(x, veh)
        h1 = np.tanh(z @ eff["W1T"] + eff["b1"])
        h2 = np.tanh(h1 @ eff["W2T"] + eff["b2"])
        a = h2 @ eff["w3"] + eff["b3"][0]
        return (a, (z, h1, h2)) if cache else a

    def backward_x(self, eff: dict, h1, h2, da):
        """dx (n,3) in physical units, plus dp1, dp2."""
        dp2 = (da[:, None] * eff["w3"]) * (1 - h2 * h2)
        dp1 = (dp2 @ eff["W2"]) * (1 - h1 * h1)
        dz = dp1 @ eff["W1"]
        dx = dz[:, :3].copy()
        dx[:, 2] *= -1
        return dx / self.std, dp1, dp2

    def backward(self, eff: dict, cache, da, geff: dict):
        z, h1, h2 = cache
        dx, dp1, dp2 = self.backward_x(eff, h1, h2, da)
        AccNet.accumulate_weight_grads(geff, z, h1, h2, da, dp1, dp2)
        return dx


class BoundEmbSlot:
    """Callable f(x[n,3], veh[n]) for fixed parameters."""

    def __init__(self, net: EmbNet, params: dict):
        self.net, self.params = net, params
        self.eff = net.effective(params)

    def __call__(self, x, veh):
        return self.net.forward(self.eff, x, veh).astype(self.net.dtype)


# ------------------------------------------------------------------ losses
def acc_loss(net: EmbNet, eff, X, veh, y, geff=None, scale: float = 1.0) -> float:
    if geff is None:
        a = net.forward(eff, X, veh)
        return float(np.mean((a - y) ** 2))
    a, cache = net.forward(eff, X, veh, cache=True)
    diff = a - y
    loss = float(np.mean(diff * diff))
    da = diff * net.dtype.type(2.0 * scale / len(diff))
    net.backward(eff, cache, da, geff)
    return loss


def rollout_loss(net: EmbNet, eff, seg, veh, input_std, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0) -> float:
    """stage1 rollout_loss with a per-segment (column) vehicle one-hot appended to the net input."""
    dtype = net.dtype
    XT, VT, XL, VL = (np.ascontiguousarray(seg[i], dtype=dtype) for i in range(4))
    if XT.shape[0] < horizon + 1:
        raise ValueError("segments shorter than horizon+1")
    n = XT.shape[1]
    dtf, zero = dtype.type(dt), dtype.type(0)
    gs, ss = dtype.type(float(input_std[0])), dtype.type(float(input_std[2]))
    TG = XL - XT
    m0, m1, m2 = net.mean
    s0, s1, s2 = net.std
    W1T, W2T, w3, b1, b2, b3 = eff["W1T"], eff["W2T"], eff["w3"], eff["b1"], eff["b2"], eff["b3"][0]
    onehot = net.eye[np.asarray(veh, dtype=np.int64)]
    grad = geff is not None
    nsc = horizon - warmup
    if grad:
        Z = np.empty((horizon, n, IN_DIM), dtype)
        H1 = np.empty((horizon, n, 64), dtype)
        H2 = np.empty((horizon, n, 64), dtype)
        MASK = np.empty((horizon, n), dtype)
    EV = np.empty((max(nsc, 0), n), dtype)
    EG = np.empty((max(nsc, 0), n), dtype)
    x, v = XT[0].copy(), VT[0].copy()
    for k in range(horizon):
        z = np.empty((n, IN_DIM), dtype) if not grad else Z[k]
        z[:, 0] = ((XL[k] - x) - m0) / s0
        z[:, 1] = ((VL[k] - v) - m1) / s1
        z[:, 2] = -((v - m2) / s2)
        z[:, 3:] = onehot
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
    cv = dtype.type(scale) / (ss * N)
    cx = -dtype.type(scale) / (gs * N)
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    for k in range(horizon - 1, -1, -1):
        gx, gv = carry_x, carry_v
        if k >= warmup:
            gx = gx + cx * EG[k - warmup]
            gv = gv + cv * EV[k - warmup]
        gv = gv + dtf * gx
        gu = gv * MASK[k]
        da = dtf * gu
        dx, dp1, dp2 = net.backward_x(eff, H1[k], H2[k], da)
        AccNet.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], da, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    return loss


def validation_losses(net: EmbNet, eff, Xv, vv, yv, seg_v, seg_veh, input_std, dt=0.1, horizon=80, warmup=30):
    pred = np.concatenate([net.forward(eff, Xv[s:s + 8192], vv[s:s + 8192]) for s in range(0, len(Xv), 8192)])
    acc = float(np.mean((pred - yv) ** 2, dtype=net.dtype))
    return acc, rollout_loss(net, eff, seg_v, seg_veh, input_std, dt, horizon, warmup)
