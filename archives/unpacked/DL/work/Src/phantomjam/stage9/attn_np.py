"""Numpy (float32) forward of the exported Stage-9 transformer (no torch) + stateful bound component for the Stage-2 replay.

Architecture (identical to engine.TransformerEns.pred): input z = ((x-mean)/std)*[1,1,-1] for the last L samples of raw
[gap, dv, v]; token = z @ Win + bin + pos[i] (+ vemb[vehicle]); nl pre-LN blocks (causal MHA, tanh-GELU FF), final LN on the last
token, linear head -> acceleration.
"""
from __future__ import annotations

import numpy as np

SIGN = np.array([1.0, 1.0, -1.0], np.float32)


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    return (0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi).astype(np.float32) * (x + 0.044715 * x ** 3)))).astype(np.float32)


class NpTransformer:
    def __init__(self, z, heads=2):
        self.p = {k: np.asarray(z[k], np.float32) for k in z.files if k not in ("variant", "best_epoch", "input_mean", "input_std")}
        self.mean, self.std = np.asarray(z["input_mean"], np.float32), np.asarray(z["input_std"], np.float32)
        self.vehicle = "vemb" in self.p
        self.L = self.p["pos"].shape[0]
        self.d = self.p["pos"].shape[1]
        self.nl = sum(1 for k in self.p if k.startswith("Wqkv_"))
        self.H = heads
        self.hist_len = self.L - 1

    def forward(self, raw, veh):
        """raw (n,L,3) float32 [gap,dv,v]; veh (n,) int -> (n,) acceleration."""
        p, d, H = self.p, self.d, self.H
        n, L, _ = raw.shape
        z = ((raw - self.mean) / self.std * SIGN).astype(np.float32)
        h = z @ p["Win"] + p["bin"] + p["pos"][None]
        if self.vehicle:
            h = h + p["vemb"][veh][:, None, :]
        mask = np.triu(np.ones((L, L), bool), 1)
        for l in range(self.nl):
            x = _ln(h, p[f"g1_{l}"], p[f"be1_{l}"])
            qkv = (x @ p[f"Wqkv_{l}"] + p[f"bqkv_{l}"]).reshape(n, L, 3, H, d // H)
            q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))       # (n,H,L,dh)
            s = q @ k.transpose(0, 1, 3, 2) / np.float32(np.sqrt(d // H))
            s = np.where(mask, np.float32(-1e30), s)
            s = s - s.max(-1, keepdims=True)
            e = np.exp(s)
            a = (e / e.sum(-1, keepdims=True)) @ v                                     # (n,H,L,dh)
            a = a.transpose(0, 2, 1, 3).reshape(n, L, d)
            h = h + a @ p[f"Wo_{l}"] + p[f"bo_{l}"]
            x = _ln(h, p[f"g2_{l}"], p[f"be2_{l}"])
            h = h + _gelu(x @ p[f"Wf1_{l}"] + p[f"bf1_{l}"]) @ p[f"Wf2_{l}"] + p[f"bf2_{l}"]
        last = _ln(h[:, -1], p["gf"], p["bef"])
        return (last @ p["Wh"] + p["bh"])[:, 0].astype(np.float32)


class BoundAttn:
    """Stage-2 stateful component: state = (buffer of the previous L-1 raw samples, vehicle idx)."""

    def __init__(self, net: NpTransformer):
        self.net, self.hist_len, self.dtype = net, net.hist_len, np.float32

    def init_state(self, pre):
        h = np.asarray(pre["hist"])
        P = self.net.L - 1
        return (np.ascontiguousarray(h[:, h.shape[1] - P:, :], dtype=np.float32), np.asarray(pre["veh"], np.int64))

    def step(self, state, x, c=None):
        buf, veh = state
        win = np.concatenate([buf, np.asarray(x, np.float32)[:, None, :]], axis=1)
        a = self.net.forward(win, veh)
        return a, (np.ascontiguousarray(win[:, 1:]), veh)
