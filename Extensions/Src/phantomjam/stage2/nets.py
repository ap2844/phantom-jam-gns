"""Stage 2 models. Common interface (used by train.py / evaluate.py / tests):

  kind, prehist (recorded samples needed BEFORE the rollout start sample), min_run (recorded predecessors needed
  by an acc-loss row), init_params(seed), effective(params), zeros_like_params(), param_grads(params, geff),
  acc_batch(prep, split, idx), predict(eff, batch), acc_loss(eff, batch, geff, scale),
  rollout_loss(eff, seg, dt, horizon, warmup, geff, scale), bound(params) -> stateful float32 system component.

mlp      stage1 AccNet (monotone / unconstrained); losses are Stage 1's own code (bit-identical path).
lag      AccNet f_theta plus rho (1 scalar), gamma = sigmoid(rho), a_t = gamma a_{t-1} + (1-gamma) f(x_t).
history  tanh MLP on the last L samples of standardised [gap, dv, v] (flattened), hidden 36-36-1, unconstrained.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1 import losses as L1
from phantomjam.stage1.nets import AccNet, BoundNet, KEYS, sigmoid
from phantomjam.stage2 import data as D2
from phantomjam.stage2 import losses as L2

TYPES = ("human", "ACC-min", "ACC-max")


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


# ============================================================================== bound (stateful) components
class BoundMemoryless:
    """Wraps f(x[n,3]) -> a[n] as a stateful component (state None)."""

    def __init__(self, f):
        self.f = f
        self.hist_len = 0

    def init_state(self, pre):
        return None

    def step(self, state, x, c=None):
        return np.asarray(self.f(x)), None


class BoundLag:
    def __init__(self, model: "LagModel", params: dict):
        self.model, self.eff = model, model.effective(params)
        self.dtype, self.hist_len = model.dtype, 0

    def init_state(self, pre):
        key = "a_prev" if self.model.lag_init == "prev" else "a_start"
        return np.array(pre[key], dtype=self.dtype, copy=True)

    def step(self, a_prev, x, c=None):
        u = self.model.net.forward(self.eff, x)
        g = self.eff["gamma"]
        a = (g * a_prev + (self.dtype.type(1) - g) * u).astype(self.dtype)
        return a, a


class BoundHist:
    def __init__(self, model: "HistModel", params: dict):
        self.model, self.eff = model, model.effective(params)
        self.dtype, self.hist_len = model.dtype, model.L - 1

    def init_state(self, pre):
        h = np.asarray(pre["hist"])
        P = self.model.L - 1
        if h.shape[1] < P:
            raise ValueError("prehistory shorter than L-1")
        return np.ascontiguousarray(h[:, h.shape[1] - P:, :], dtype=self.dtype)

    def step(self, buf, x, c=None):
        win = np.concatenate([buf, np.asarray(x, dtype=self.dtype)[:, None, :]], axis=1)
        a = self.model.forward(self.eff, self.model.window_z(win)).astype(self.dtype)
        return a, np.ascontiguousarray(win[:, 1:])


# ============================================================================== models
class MLPModel:
    kind = "mlp"
    prehist = 0
    min_run = 0

    def __init__(self, variant, mean, std, dtype=np.float32, **_):
        self.variant, self.dtype = variant, np.dtype(dtype)
        self.net = AccNet(variant, mean, std, dtype)
        self.mean, self.std = self.net.mean, self.net.std

    def init_params(self, seed):
        return self.net.init_params(seed)

    def effective(self, params):
        return self.net.effective(params)

    def zeros_like_params(self):
        return self.net.zeros_like_params()

    def param_grads(self, params, geff):
        return self.net.param_grads(params, geff)

    def draw_idx(self, prep, rng, bs):
        return rng.integers(0, len(prep.X["train"]), size=bs)       # identical to Stage 1

    def acc_batch(self, prep, split, idx):
        return prep.X[split][idx], prep.y[split][idx]

    def predict(self, eff, batch):
        return self.net.forward(eff, batch[0])

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        return L1.acc_loss(self.net, eff, batch[0], batch[1], geff, scale)

    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        return L1.rollout_loss(self.net, eff, seg[:4], self.std, dt, horizon, warmup, geff, scale)

    def bound(self, params):
        return BoundMemoryless(BoundNet(self.net, params))

    def meta(self):
        return {"model": "mlp", "variant": self.variant}


class LagModel(MLPModel):
    kind = "lag"
    min_run = 1

    def __init__(self, variant, mean, std, dtype=np.float32, tau0=0.3, lag_init="prev", dt=0.1,
                 lag_acc_mode="teacher", **_):
        super().__init__(variant, mean, std, dtype)
        if lag_acc_mode not in ("teacher", "u"):
            raise ValueError("lag_acc_mode must be 'teacher' or 'u'")
        # "teacher": one-step acc loss MSE(g a_rec[t-1] + (1-g) f(x_t), a_t) (rows need a predecessor).
        # "u": acc loss = MSE(f(x_t), a_t) over ALL rows (Stage-1 form); gamma is learned through the rollout only.
        self.lag_acc_mode = lag_acc_mode
        self.min_run = 1 if lag_acc_mode == "teacher" else 0
        if lag_init not in ("prev", "first"):
            raise ValueError("lag_init must be 'prev' or 'first'")
        self.tau0, self.lag_init, self.dt = float(tau0), lag_init, float(dt)
        # 'prev': rollout state a_{-1} = recorded a of the sample BEFORE the first rollout sample (1 extra recorded
        # sample); 'first': recorded a at the first rollout sample itself (no extra sample).
        self.prehist = 1 if lag_init == "prev" else 0

    def init_params(self, seed):
        p = self.net.init_params(seed)
        p["rho"] = np.array([logit(float(np.exp(-self.dt / self.tau0)))], dtype=self.dtype)
        return p

    def effective(self, params):
        e = self.net.effective({k: params[k] for k in KEYS})
        e["gamma"] = self.dtype.type(sigmoid(np.asarray(params["rho"][0], dtype=self.dtype)))
        return e

    def zeros_like_params(self):
        g = self.net.zeros_like_params()
        g["rho"] = np.zeros(1, dtype=self.dtype)
        return g

    def param_grads(self, params, geff):
        g = self.net.param_grads(params, geff)
        gam = float(self.dtype.type(sigmoid(np.asarray(params["rho"][0], dtype=self.dtype))))
        g["rho"] = (geff["rho"] * self.dtype.type(gam * (1.0 - gam))).astype(self.dtype)
        return g

    def draw_idx(self, prep, rng, bs):
        if self.lag_acc_mode == "u":
            return rng.integers(0, len(prep.X["train"]), size=bs)      # identical to Stage 1
        valid = prep.valid_idx("train", self.min_run)       # rows with a recorded predecessor a_{t-1}
        return valid[rng.integers(0, len(valid), size=bs)]

    def acc_batch(self, prep, split, idx):
        if self.lag_acc_mode == "u":
            return prep.X[split][idx], prep.y[split][idx]
        return prep.X[split][idx], prep.y[split][idx], prep.aprev[split][idx]

    def predict(self, eff, batch):
        if self.lag_acc_mode == "u":
            return self.net.forward(eff, batch[0])
        X, _, ap = batch
        g = eff["gamma"]
        return g * ap + (self.dtype.type(1) - g) * self.net.forward(eff, X)

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        if self.lag_acc_mode == "u":
            return L1.acc_loss(self.net, eff, batch[0], batch[1], geff, scale)      # d/d rho == 0
        return L2.lag_acc_loss(self, eff, batch, geff, scale)

    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        return L2.lag_rollout_loss(self, eff, seg, dt, horizon, warmup, geff, scale)

    def bound(self, params):
        return BoundLag(self, params)

    def meta(self):
        return {"model": "lag", "variant": self.variant, "tau0": self.tau0, "lag_init": self.lag_init, "lag_acc_mode": self.lag_acc_mode}


class HistModel:
    kind = "history"

    def __init__(self, mean, std, dtype=np.float32, L=10, hidden=36, **_):
        self.dtype, self.L, self.hidden = np.dtype(dtype), int(L), int(hidden)
        self.mean = np.asarray(mean, dtype=self.dtype).reshape(3)
        self.std = np.asarray(std, dtype=self.dtype).reshape(3)
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")
        d, h = 3 * self.L, self.hidden
        self.shapes = {"W1": (h, d), "b1": (h,), "W2": (h, h), "b2": (h,), "W3": (1, h), "b3": (1,)}
        self.fan = {"W1": d, "b1": d, "W2": h, "b2": h, "W3": h, "b3": h}
        self.prehist = self.min_run = self.L - 1
        self.mean_t, self.std_t = np.tile(self.mean, self.L), np.tile(self.std, self.L)
        self.variant = "unconstrained"

    def n_params(self):
        return int(sum(int(np.prod(s)) for s in self.shapes.values()))

    def init_params(self, seed):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x41157]))
        u = {k: rng.random(self.shapes[k]) for k in ("W1", "W2", "W3", "b1", "b2", "b3")}
        return {k: np.ascontiguousarray((2 * u[k] - 1) / np.sqrt(self.fan[k]), dtype=self.dtype) for k in KEYS}

    def effective(self, params):
        e = dict(params)
        e["W1T"], e["W2T"] = np.ascontiguousarray(params["W1"].T), np.ascontiguousarray(params["W2"].T)
        e["w3"] = np.ascontiguousarray(params["W3"][0])
        return e

    def zeros_like_params(self):
        return {k: np.zeros(self.shapes[k], dtype=self.dtype) for k in KEYS}

    def param_grads(self, params, geff):
        return {k: geff[k] for k in KEYS}

    def window_z(self, win):
        n = win.shape[0]
        return (np.asarray(win, dtype=self.dtype).reshape(n, 3 * self.L) - self.mean_t) / self.std_t

    def forward(self, eff, z, cache=False):
        h1 = np.tanh(z @ eff["W1T"] + eff["b1"])
        h2 = np.tanh(h1 @ eff["W2T"] + eff["b2"])
        a = h2 @ eff["w3"] + eff["b3"][0]
        return (a, (z, h1, h2)) if cache else a

    def backward(self, eff, cache, da, geff):
        z, h1, h2 = cache
        dp2 = (da[:, None] * eff["w3"]) * (1 - h2 * h2)
        dp1 = (dp2 @ eff["W2"]) * (1 - h1 * h1)
        AccNet.accumulate_weight_grads(geff, z, h1, h2, da, dp1, dp2)

    def draw_idx(self, prep, rng, bs):
        valid = prep.valid_idx("train", self.min_run)
        return valid[rng.integers(0, len(valid), size=bs)]

    def acc_batch(self, prep, split, idx):
        return D2.gather_windows(prep.X[split], idx, self.L), prep.y[split][idx]

    def predict(self, eff, batch):
        return self.forward(eff, self.window_z(batch[0]))

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        return L2.hist_acc_loss(self, eff, batch, geff, scale)

    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        return L2.hist_rollout_loss(self, eff, seg, dt, horizon, warmup, geff, scale)

    def bound(self, params):
        return BoundHist(self, params)

    def meta(self):
        return {"model": "history", "variant": "unconstrained", "history_len": self.L, "hidden": self.hidden}


def build_model(cfg: dict, mean, std, dtype=np.float32):
    kind = cfg.get("model", "mlp")
    if kind == "mlp":
        return MLPModel(cfg["weights"], mean, std, dtype)
    if kind == "lag":
        return LagModel(cfg["weights"], mean, std, dtype, tau0=cfg.get("tau0", 0.3), lag_init=cfg.get("lag_init", "prev"),
                        lag_acc_mode=cfg.get("lag_acc_mode", "teacher"))
    if kind == "history":
        if cfg.get("weights", "unconstrained") != "unconstrained":
            raise ValueError("history model is unconstrained only")
        return HistModel(mean, std, dtype, L=cfg.get("history_len", 10), hidden=cfg.get("hidden", 36))
    raise ValueError(f"unknown model {kind}")


def model_from_npz(z, dtype=np.float32):
    """(model, params) from a saved params.npz (stage1-compatible files load as mlp)."""
    kind = str(z["model"]) if "model" in z.files else "mlp"
    cfg = {"model": kind, "weights": str(z["variant"])}
    if kind == "lag":
        cfg.update(tau0=float(z["tau0"]), lag_init=str(z["lag_init"]),
                   lag_acc_mode=str(z["lag_acc_mode"]) if "lag_acc_mode" in z.files else "teacher")
    if kind == "history":
        cfg.update(history_len=int(z["history_len"]), hidden=int(z["hidden"]))
    model = build_model(cfg, z["input_mean"], z["input_std"], dtype)
    keys = list(KEYS) + (["rho"] if kind == "lag" else [])
    return model, {k: np.asarray(z[k], dtype=dtype) for k in keys}

