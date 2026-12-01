"""Adam (torch defaults) and global-norm gradient clipping (torch clip_grad_norm_ semantics)."""
from __future__ import annotations

import numpy as np


def global_norm(grads: dict) -> float:
    return float(np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())))


def clip_grad_norm(grads: dict, max_norm: float) -> float:
    """In place. coef = min(1, max_norm / (norm + 1e-6)), exactly torch. Returns the pre-clip norm."""
    norm = global_norm(grads)
    coef = min(1.0, max_norm / (norm + 1e-6))
    if coef < 1.0:
        for g in grads.values():
            g *= g.dtype.type(coef)
    return norm


class Adam:
    """torch.optim.Adam: lr 1e-3, betas (.9,.999), eps 1e-8, weight_decay 0 (L2-style if non-zero)."""

    def __init__(self, params: dict, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {k: np.zeros_like(p) for k, p in params.items()}
        self.v = {k: np.zeros_like(p) for k, p in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2_sqrt = float(np.sqrt(1.0 - self.b2 ** self.t))
        step_size = self.lr / bc1
        for k, p in params.items():
            g = grads[k]
            if self.wd:
                g = g + p.dtype.type(self.wd) * p
            m, v = self.m[k], self.v[k]
            m *= p.dtype.type(self.b1)
            m += p.dtype.type(1 - self.b1) * g
            v *= p.dtype.type(self.b2)
            v += p.dtype.type(1 - self.b2) * (g * g)
            denom = np.sqrt(v) / p.dtype.type(bc2_sqrt) + p.dtype.type(self.eps)
            p -= p.dtype.type(step_size) * (m / denom)
