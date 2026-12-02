"""numpy forward pass of Subhi's MonotoneAccelerationMLP (src_main monotone_mlp.py), float32."""
from __future__ import annotations

import numpy as np


def softplus32(x: np.ndarray, dtype=np.float32) -> np.ndarray:
    """torch.nn.functional.softplus (beta=1, threshold=20), overflow-safe, in `dtype`."""
    x = np.asarray(x, dtype=dtype)
    big = x > dtype(20.0)
    safe = np.where(big, dtype(0.0), x)
    return np.where(big, x, np.log1p(np.exp(safe))).astype(dtype)


class MonotoneNet:
    """z=(x-mean)/std; z[...,2]*=-1; tanh(W1 z+b1); tanh(W2 h+b2); W3 h+b3, W=softplus(raw)."""

    N_PARAMS = 4481

    def __init__(self, state: dict, mean=None, std=None, dtype=np.float32):
        self.dtype = dtype
        sd = {k: np.asarray(v, dtype=dtype) for k, v in state.items()}
        self.mean = np.asarray(sd["input_mean"] if mean is None else mean, dtype=dtype)
        self.std = np.asarray(sd["input_std"] if std is None else std, dtype=dtype)
        self.raw = [sd["layer1.raw_weight"], sd["layer2.raw_weight"], sd["output_layer.raw_weight"]]
        self.bias = [sd["layer1.bias"], sd["layer2.bias"], sd["output_layer.bias"]]
        self.w = [softplus32(r, dtype) for r in self.raw]
        self.n_params = int(sum(r.size for r in self.raw) + sum(b.size for b in self.bias))
        shapes = [r.shape for r in self.raw]
        if shapes != [(64, 3), (64, 64), (1, 64)] or self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError(f"unexpected network shapes {shapes}")
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        z = (x - self.mean) / self.std
        z = np.stack([z[..., 0], z[..., 1], -z[..., 2]], axis=-1)
        h = np.tanh(z @ self.w[0].T + self.bias[0])
        h = np.tanh(h @ self.w[1].T + self.bias[1])
        return (h @ self.w[2].T + self.bias[2])[..., 0].astype(self.dtype)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """Analytic d a / d [gap, dv, v] (physical units) at rows of x, shape (n, 3)."""
        x = np.asarray(x, dtype=self.dtype)
        z = (x - self.mean) / self.std
        z = np.stack([z[..., 0], z[..., 1], -z[..., 2]], axis=-1)
        h1 = np.tanh(z @ self.w[0].T + self.bias[0])
        h2 = np.tanh(h1 @ self.w[1].T + self.bias[1])
        g2 = self.w[2][0] * (1 - h2 ** 2)                       # (n,64)
        g1 = (g2 @ self.w[1]) * (1 - h1 ** 2)                   # (n,64)
        dz = g1 @ self.w[0]                                     # (n,3) wrt transformed z
        dz = dz * np.array([1, 1, -1], dtype=self.dtype)       # undo the sign flip
        return dz / self.std


class SubhiSystem:
    """Per-seed system {human, ACC-min, ACC-max}: f(x[n,3] physical [gap,dv,v], c[n] int index in TYPES)."""

    def __init__(self, nets: dict, types=("human", "ACC-min", "ACC-max")):
        self.nets, self.types = nets, tuple(types)

    def __call__(self, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        c = np.asarray(c)
        out = np.full(len(x), np.nan, dtype=np.float32)
        for i, t in enumerate(self.types):
            m = c == i
            if m.any():
                out[m] = self.nets[t](x[m])
        return out

