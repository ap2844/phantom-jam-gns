"""Stability / sign penalties on the tanh MLP (3-64-64-1) with analytic second-order gradients.

Both penalties act on the partial derivatives of the learned law a = f(gap s, dv, v) (dv = v_leader - v, OUR convention),
in physical units:   f_s = df/ds,  g := f_dv = df/ddv,  f_v = df/dv.   (input transform z = [(s-m0)/s0, (dv-m1)/s1,
-(v-m2)/s2]; f_s = gz0/s0, g = gz1/s1, f_v = -gz2/s2 with gz = df/dz, computed analytically)

(1) "sign"  (Phase C3, soft sign penalty):   Psi = mean_{states}[ relu(-f_s) + relu(-g) + relu(f_v) ]
        states = `n_states` (4096) training rows drawn from the train split at every step.
(2) "cf"    (cf-stability "jacobian" penalty; see below):  per sampled near-equilibrium state
        Psi_i = relu(m_cf - M) + relu(-f_s) + relu(-g) + relu(f_v - g),   M = f_v^2 - 2 f_v g - 2 f_s  (= 2 m, our margin
        m = f_v^2/2 - g f_v - f_s), m_cf = 0.5 (their `margin`), averaged over states whose equilibrium was found.
    Source (Gorod89/cf-stability @0e41286, read 2026-11-30): stability/penalties.py (jacobian kind), stability/analytic.py
    (criterion: margin = f_v^2 + 2 f_v f_dv - 2 f_s with THEIR dv = v - v_lead, i.e. f_dv(theirs) = -g; terms relu(f_dv),
    relu(f_v + f_dv) become relu(-g), relu(f_v - g)), stability/equilibrium.py (equilibrium spacing = first upward zero crossing of
    f(s, 0, v) on 400 spacings in [1,200] m + 50 bisections, detached; speeds ~ U[5,30], n_equilibria=16), train/trainer.py
    (loss += weight * penalty, weight 1.0, every=1), configs/train.yaml (kind none|jacobian..., weight 1.0, margin 0.5).
    NOT reproduced ("cf-intent reimplementation"): training-data band anchoring of the equilibria, the existence term
    (existence_weight 1.0), validation-penalty feasibility model selection (we select on the unchanged val_total).
    Partials are taken at the detached equilibrium state (s*, 0, v) so the gradient wrt the weights is the second-order
    path through the input gradient only.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1 import losses as L1
from phantomjam.stage2.nets import MLPModel

SCAN_LO, SCAN_HI, SCAN_N, BISECT = 1.0, 200.0, 400, 50


def partials_fwd(net, eff, X):
    """f_s, g, f_v for physical states X (n,3) [gap, dv, v]; returns (f_s, g, f_v, cache)."""
    dt = net.dtype
    z = net.transform(np.asarray(X, dtype=dt))
    h1 = np.tanh(z @ eff["W1T"] + eff["b1"])
    h2 = np.tanh(h1 @ eff["W2T"] + eff["b2"])
    d1, d2 = 1 - h1 * h1, 1 - h2 * h2
    u2 = eff["w3"] * d2
    t1 = u2 @ eff["W2"]
    u1 = t1 * d1
    gz = u1 @ eff["W1"]
    f_s, g, f_v = gz[:, 0] / net.std[0], gz[:, 1] / net.std[1], -gz[:, 2] / net.std[2]
    return f_s, g, f_v, (z, h1, h2, d1, d2, u2, t1, u1)


def partials_bwd(net, eff, cache, c, geff):
    """geff += d(sum_n sum_k c[n,k] gz[n,k])/dparams; c = dPsi/dgz (n,3)."""
    z, h1, h2, d1, d2, u2, t1, u1 = cache
    geff["W1"] += u1.T @ c
    du1 = c @ eff["W1"].T
    dt1, dd1 = du1 * d1, du1 * t1
    geff["W2"] += u2.T @ dt1
    du2 = dt1 @ eff["W2"].T
    geff["W3"] += ((du2 * d2).sum(0))[None, :]
    dd2 = du2 * eff["w3"]
    dh2 = -2 * h2 * dd2
    dp2 = dh2 * d2
    geff["W2"] += dp2.T @ h1
    geff["b2"] += dp2.sum(0)
    dh1 = -2 * h1 * dd1 + dp2 @ eff["W2"]
    dp1 = dh1 * d1
    geff["W1"] += dp1.T @ z
    geff["b1"] += dp1.sum(0)


def _relu_pos(x):
    return (x > 0).astype(x.dtype)


def sign_terms(f_s, g, f_v):
    """value of mean-free per-state terms and derivatives wrt (f_s, g, f_v)."""
    val = np.maximum(-f_s, 0) + np.maximum(-g, 0) + np.maximum(f_v, 0)
    return val, (-_relu_pos(-f_s), -_relu_pos(-g), _relu_pos(f_v))


def cf_terms(f_s, g, f_v, margin):
    M = f_v * f_v - 2 * f_v * g - 2 * f_s
    val = np.maximum(margin - M, 0) + np.maximum(-f_s, 0) + np.maximum(-g, 0) + np.maximum(f_v - g, 0)
    a = _relu_pos(margin - M)                      # d relu(m - M) = -a dM
    dM_fs, dM_g, dM_fv = -2.0, -2.0 * f_v, 2 * f_v - 2 * g
    d_fs = -a * dM_fs - _relu_pos(-f_s)
    d_g = -a * dM_g - _relu_pos(-g) - _relu_pos(f_v - g)
    d_fv = -a * dM_fv + _relu_pos(f_v - g)
    return val, (d_fs, d_g, d_fv)


def penalty(net, eff, X, kind, margin=0.5, mask=None, weight=1.0, geff=None):
    """Mean penalty over rows of X (masked mean when mask given); accumulates weight*dPsi/dparams into geff."""
    f_s, g, f_v, cache = partials_fwd(net, eff, X)
    val, (d_fs, d_g, d_fv) = sign_terms(f_s, g, f_v) if kind == "sign" else cf_terms(f_s, g, f_v, net.dtype.type(margin))
    if mask is None:
        mask = np.ones(len(X), bool)
    cnt = max(int(mask.sum()), 1)
    m = mask.astype(net.dtype) / cnt
    psi = float((val * m).sum())
    if geff is not None and weight != 0.0:
        w = net.dtype.type(weight)
        c = np.stack([d_fs * m / net.std[0], d_g * m / net.std[1], -d_fv * m / net.std[2]], axis=1).astype(net.dtype) * w
        partials_bwd(net, eff, cache, c, geff)
    return psi


# ------------------------------------------------------------------------------------------ cf equilibria
def find_equilibria(net, eff, speeds):
    """spacing s*(v): first upward zero crossing of f(s,0,v) on SCAN_N spacings in [1,200] m, then BISECT bisections.
    Returns (s_star (k,), found (k,))."""
    dt = net.dtype
    k = len(speeds)
    sp = np.linspace(SCAN_LO, SCAN_HI, SCAN_N).astype(dt)
    X = np.empty((k, SCAN_N, 3), dt)
    X[..., 0], X[..., 1], X[..., 2] = sp[None, :], 0, np.asarray(speeds, dt)[:, None]
    a = net.forward(eff, X.reshape(-1, 3)).reshape(k, SCAN_N)
    up = (a[:, :-1] < 0) & (a[:, 1:] >= 0)
    found = up.any(1)
    i0 = np.argmax(up, axis=1)
    lo, hi = sp[i0].copy(), sp[i0 + 1].copy()
    v = np.asarray(speeds, dt)
    for _ in range(BISECT):
        mid = 0.5 * (lo + hi)
        am = net.forward(eff, np.stack([mid, np.zeros(k, dt), v], axis=1))
        neg = am < 0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    return 0.5 * (lo + hi), found


# ------------------------------------------------------------------------------------------ model
class PenaltyMLPModel(MLPModel):
    """Stage-2 MLPModel + penalty on the one-step (acc) loss path.  kind stays "mlp" (same params / replay).
    weight 0 is never routed here (registry returns the unchanged MLPModel => bit-identical to Stage 1)."""

    def __init__(self, variant, mean, std, dtype=np.float32, penalty_kind="sign", penalty_weight=1.0,
                 penalty_margin=0.5, penalty_states=4096, penalty_n_eq=16, penalty_vmin=5.0, penalty_vmax=30.0, **kw):
        super().__init__(variant, mean, std, dtype)
        if penalty_kind not in ("sign", "cf"):
            raise ValueError("penalty_kind must be sign or cf")
        self.pen_kind, self.pen_w, self.pen_margin = penalty_kind, float(penalty_weight), float(penalty_margin)
        self.pen_states, self.pen_neq = int(penalty_states), int(penalty_n_eq)
        self.pen_v = (float(penalty_vmin), float(penalty_vmax))
        self._pen = None
        self.last_penalty = float("nan")

    def draw_idx(self, prep, rng, bs):
        idx = rng.integers(0, len(prep.X["train"]), size=bs)                 # identical to Stage 1
        if self.pen_kind == "sign":
            self._pen = prep.X["train"][rng.integers(0, len(prep.X["train"]), size=self.pen_states)]
        else:
            self._pen = self.pen_v[0] + (self.pen_v[1] - self.pen_v[0]) * rng.random(self.pen_neq)
        return idx

    def acc_batch(self, prep, split, idx):
        b = (prep.X[split][idx], prep.y[split][idx])
        if split == "train" and self._pen is not None:
            b, self._pen = b + (self._pen,), None
        return b

    def penalty_states(self, eff, aux):
        """(X, mask) states for the penalty from the per-step auxiliary draw."""
        if self.pen_kind == "sign":
            return aux, None
        s, found = find_equilibria(self.net, eff, aux)
        X = np.stack([s, np.zeros_like(s), np.asarray(aux, self.dtype)], axis=1)
        return X, found

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        loss = L1.acc_loss(self.net, eff, batch[0], batch[1], geff, scale)
        if geff is not None and len(batch) == 3:
            X, mask = self.penalty_states(eff, batch[2])
            self.last_penalty = penalty(self.net, eff, X, self.pen_kind, self.pen_margin, mask, self.pen_w, geff)
        return loss

    def meta(self):
        return {**super().meta(), "penalty_kind": self.pen_kind, "penalty_weight": self.pen_w,
                "penalty_margin": self.pen_margin, "penalty_states": self.pen_states, "penalty_n_eq": self.pen_neq,
                "penalty_speed_range": list(self.pen_v)}
