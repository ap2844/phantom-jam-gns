"""Generalised 3-64-64-1 MLP (activation choice, bounded output) with analytic gradients, plus the new loss terms.

GNet(act, out_c, out_r):  h = act(W x + b) twice, g = w3.h2 + b3,  a = g              (no bound)
                                                           or a = c + r tanh(g)       (bounded output)
Activations: tanh / softplus / silu. Init = AccNet unconstrained init (U(+-1/sqrt(fan_in))) for all activations.
New loss terms (each has a float64 finite-difference test in Tests/test_stage10_*.py):
  pull_penalty   lam * sum ||theta - theta_ref||^2
  ar1_nll        Gaussian AR(1) negative log-likelihood of acceleration residuals within contiguous windows
Also: rollout_loss_g (stage1 rollout loss for a GNet), input_grad (analytic d a / d (s, dv, v) for any AccNet/GNet).
"""
from __future__ import annotations

import numpy as np

import phantomjam.stage0  # noqa: F401
from phantomjam.stage1.nets import AccNet, KEYS, sigmoid

ACTS = ("tanh", "softplus", "silu")


def act_fn(name: str, p: np.ndarray):
    """(h, dh/dp) of the activation."""
    if name == "tanh":
        h = np.tanh(p)
        return h, 1 - h * h
    if name == "softplus":
        return np.logaddexp(p.dtype.type(0), p), sigmoid(p)
    if name == "silu":
        s = sigmoid(p)
        return p * s, s * (1 + p * (1 - s))
    raise ValueError(f"unknown activation {name}")


class GNet(AccNet):
    def __init__(self, mean, std, dtype=np.float32, act: str = "tanh", out_c=None, out_r=None):
        super().__init__("unconstrained", mean, std, dtype)
        if act not in ACTS:
            raise ValueError(f"unknown activation {act}")
        self.act = act
        self.bound = out_c is not None
        if self.bound and not (out_r is not None and out_r > 0):
            raise ValueError("bounded output needs out_r > 0")
        self.out_c = None if not self.bound else self.dtype.type(out_c)
        self.out_r = None if not self.bound else self.dtype.type(out_r)

    def forward(self, eff, x, cache: bool = False):
        z = self.transform(np.asarray(x, dtype=self.dtype))
        h1, d1 = act_fn(self.act, z @ eff["W1T"] + eff["b1"])
        h2, d2 = act_fn(self.act, h1 @ eff["W2T"] + eff["b2"])
        g = h2 @ eff["w3"] + eff["b3"][0]
        if self.bound:
            t = np.tanh(g)
            a, fac = self.out_c + self.out_r * t, self.out_r * (1 - t * t)
        else:
            a, fac = g, None
        return (a, (z, h1, h2, d1, d2, fac)) if cache else a

    def backward_x(self, eff, aux, da):
        """aux = (h1, h2, d1, d2, fac). Returns dx (n,3 physical units), dp1, dp2, dg."""
        h1, h2, d1, d2, fac = aux
        dg = da if fac is None else da * fac
        dp2 = (dg[:, None] * eff["w3"]) * d2
        dp1 = (dp2 @ eff["W2"]) * d1
        dz = dp1 @ eff["W1"]
        dz[:, 2] *= -1
        return dz / self.std, dp1, dp2, dg

    def backward(self, eff, cache, da, geff):
        z, h1, h2, d1, d2, fac = cache
        dx, dp1, dp2, dg = self.backward_x(eff, (h1, h2, d1, d2, fac), da)
        self.accumulate_weight_grads(geff, z, h1, h2, dg, dp1, dp2)
        return dx

    def input_grad(self, eff, x):
        a, cache = self.forward(eff, x, cache=True)
        z, h1, h2, d1, d2, fac = cache
        dx, _, _, _ = self.backward_x(eff, (h1, h2, d1, d2, fac), np.ones(len(a), self.dtype))
        return a, dx


def input_grad(net: AccNet, eff: dict, x):
    """(a, d a/d(gap, dv, v)) for any AccNet (monotone or unconstrained, tanh) or GNet."""
    if isinstance(net, GNet):
        return net.input_grad(eff, x)
    a, (z, h1, h2) = net.forward(eff, x, cache=True)
    dx, _, _ = net.backward_x(eff, h1, h2, np.ones(len(a), net.dtype))
    return a, dx


def saturation(net: GNet, eff: dict, x) -> dict:
    """Fraction of hidden units whose activation slope is < 0.05 (saturated / dead), per layer, on rows x."""
    a, cache = net.forward(eff, x, cache=True)
    return {"sat1": float(np.mean(cache[3] < 0.05)), "sat2": float(np.mean(cache[4] < 0.05))}


# ------------------------------------------------------------------ generalised rollout loss (stage1 copy)
def rollout_loss_g(net: GNet, eff: dict, seg: np.ndarray, input_std, dt: float = 0.1, horizon: int = 80,
                   warmup: int = 30, geff: dict | None = None, scale: float = 1.0) -> float:
    """Same maths / op order as stage1.losses.rollout_loss, with the net's activation and output map."""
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
    grad = geff is not None
    nsc = horizon - warmup
    if grad:
        Z = np.empty((horizon, n, 3), dtype)
        H1 = np.empty((horizon, n, 64), dtype)
        H2 = np.empty((horizon, n, 64), dtype)
        D1 = np.empty((horizon, n, 64), dtype)
        D2 = np.empty((horizon, n, 64), dtype)
        FAC = np.empty((horizon, n), dtype)
        MASK = np.empty((horizon, n), dtype)
    EV = np.empty((max(nsc, 0), n), dtype)
    EG = np.empty((max(nsc, 0), n), dtype)
    x, v = XT[0].copy(), VT[0].copy()
    for k in range(horizon):
        z = np.empty((n, 3), dtype) if not grad else Z[k]
        z[:, 0] = ((XL[k] - x) - m0) / s0
        z[:, 1] = ((VL[k] - v) - m1) / s1
        z[:, 2] = -((v - m2) / s2)
        h1, d1 = act_fn(net.act, z @ W1T + b1)
        h2, d2 = act_fn(net.act, h1 @ W2T + b2)
        g = h2 @ w3 + b3
        if net.bound:
            t = np.tanh(g)
            a = net.out_c + net.out_r * t
        else:
            a = g
        u = v + dtf * a
        if grad:
            H1[k], H2[k], D1[k], D2[k] = h1, h2, d1, d2
            FAC[k] = (net.out_r * (1 - t * t)) if net.bound else 1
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
        fac = FAC[k] if net.bound else None
        dx, dp1, dp2, dg = net.backward_x(eff, (H1[k], H2[k], D1[k], D2[k], fac), da)
        net.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], dg, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    return loss


def validation_losses_g(net, eff, Xv, yv, seg_v, input_std, dt=0.1, horizon=80, warmup=30):
    pred = np.concatenate([net.forward(eff, Xv[s:s + 8192]) for s in range(0, len(Xv), 8192)])
    acc = float(np.mean((pred - yv) ** 2, dtype=net.dtype))
    return acc, rollout_loss_g(net, eff, seg_v, input_std, dt, horizon, warmup)


# ------------------------------------------------------------------ L2 pull to the parent (A3)
def pull_penalty(params: dict, ref: dict, lam: float, grads: dict | None = None) -> float:
    """lam * sum_k ||theta_k - ref_k||^2 (sum over ALL parameters); adds its gradient to `grads` if given."""
    tot = 0.0
    for k in KEYS:
        d = params[k] - ref[k]
        tot += float(np.sum(d.astype(np.float64) ** 2))
        if grads is not None:
            grads[k] += params[k].dtype.type(2.0 * lam) * d
    return lam * tot


# ------------------------------------------------------------------ bounded output helpers (B2)
def bound_from_quantiles(y, lo_q: float = 0.1, hi_q: float = 99.9, pad: float = 0.0):
    """(c, r): a in (c - r, c + r) = (q_lo, q_hi) of the train acceleration (percentiles lo_q / hi_q)."""
    lo, hi = np.percentile(np.asarray(y, np.float64), [lo_q, hi_q])
    return float(0.5 * (lo + hi)), float(0.5 * (hi - lo) * (1.0 + pad))


def bounded_init_from_linear(params: dict, c: float, r: float) -> dict:
    """Re-parametrise a linear-output net g(x) as c + r tanh(g~), g~ = (g - c)/r (same function where |g-c| << r)."""
    p = {k: np.array(v) for k, v in params.items()}
    dt = p["W3"].dtype
    p["W3"] = (p["W3"] / dt.type(r)).astype(dt)
    p["b3"] = ((p["b3"] - dt.type(c)) / dt.type(r)).astype(dt)
    return p


# ------------------------------------------------------------------ AR(1) Gaussian likelihood (C2)
def ar1_nll(net, eff: dict, win: np.ndarray, u: float, ls: float, geff: dict | None = None, scale: float = 1.0):
    """Mean per-sample AR(1) NLL (constants dropped) of residuals r = a_obs - f(x) over windows win (n, L, 4) =
    [gap, dv, v, a]. rho = tanh(u), stationary sigma = exp(ls). t = 0: 0.5(log s2 + r^2/s2);
    t >= 1: 0.5(log s2 (1-rho^2) + (r_t - rho r_{t-1})^2 / (s2 (1-rho^2))).
    Returns (loss, du, dls); accumulates scale * d loss / d weights into geff when given."""
    n, L, _ = win.shape
    X = win[:, :, :3].reshape(n * L, 3)
    a_obs = win[:, :, 3].astype(np.float64)
    if geff is None:
        pred = net.forward(eff, X)
        cache = None
    else:
        pred, cache = net.forward(eff, X, cache=True)
    r = a_obs - np.asarray(pred, np.float64).reshape(n, L)
    rho = np.tanh(u)
    s2 = np.exp(2.0 * ls)
    q = s2 * (1 - rho * rho)
    e = r[:, 1:] - rho * r[:, :-1]
    N = n * L
    loss = (np.sum(0.5 * (np.log(s2) + r[:, 0] ** 2 / s2)) +
            np.sum(0.5 * (np.log(q) + e ** 2 / q))) / N
    # gradients
    dr = np.zeros_like(r)
    dr[:, 0] = r[:, 0] / s2
    dr[:, 1:] += e / q
    dr[:, :-1] -= rho * e / q
    dr /= N
    dls = (np.sum(1.0 - r[:, 0] ** 2 / s2) + np.sum(1.0 - e ** 2 / q)) / N
    drho = np.sum(0.5 * (-2 * rho / (1 - rho * rho) - 2 * e * r[:, :-1] / q + 2 * rho * e ** 2 / (q * (1 - rho * rho)))) / N
    du = drho * (1 - rho * rho)
    if geff is not None:
        net.backward(eff, cache, (-scale * dr).reshape(-1).astype(net.dtype), geff)
    return float(loss), float(du), float(dls)


def residual_ar1(r_windows: np.ndarray):
    """(rho, sigma) from residual windows (n, L): pooled lag-1 autocorrelation and std."""
    r = np.asarray(r_windows, np.float64)
    s = float(np.sqrt(np.mean(r ** 2)))
    rho = float(np.sum(r[:, 1:] * r[:, :-1]) / max(np.sum(r[:, :-1] ** 2), 1e-12))
    return float(np.clip(rho, -0.99, 0.99)), s
