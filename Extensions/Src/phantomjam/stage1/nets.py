"""Per-controller MLP 3 -> 64 -> 64 -> 1 (tanh hidden, linear output) with hand-written backprop.

Variants
  monotone       effective W = softplus(raw); init effective U(0, 1/fan_in) via inverse softplus, bias 0.
  unconstrained  plain W; torch nn.Linear default init (W, b ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in))).
Both use the SAME input transform z = (x - mean)/std with z[...,2] negated (Subhi).

Parameters: flat dict {W1,b1,W2,b2,W3,b3} of arrays of the net dtype (float32 default).
For `monotone`, W* hold the RAW weights. Gradients are returned in the same layout.
Initialisation RNG is a numpy Generator seeded from the run seed (torch's RNG stream cannot be
reproduced); draw order is W1, W2, W3, b1, b2, b3 as U(0,1) for both variants.
"""
from __future__ import annotations

import numpy as np

SHAPES = {"W1": (64, 3), "b1": (64,), "W2": (64, 64), "b2": (64,), "W3": (1, 64), "b3": (1,)}
KEYS = tuple(SHAPES)
WKEYS = ("W1", "W2", "W3")
FAN_IN = {"W1": 3, "b1": 3, "W2": 64, "b2": 64, "W3": 64, "b3": 64}
N_PARAMS = sum(int(np.prod(s)) for s in SHAPES.values())  # 4481


def softplus(x: np.ndarray) -> np.ndarray:
    """Stable softplus log(1+exp(x)) (identical to torch within rounding; torch switches to x for x>20)."""
    return np.logaddexp(x.dtype.type(0), x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Stable sigmoid = d softplus / dx."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class AccNet:
    def __init__(self, variant: str, mean, std, dtype=np.float32):
        if variant not in ("monotone", "unconstrained"):
            raise ValueError(f"unknown variant {variant}")
        self.variant, self.dtype = variant, np.dtype(dtype)
        self.mean = np.asarray(mean, dtype=self.dtype).reshape(3)
        self.std = np.asarray(std, dtype=self.dtype).reshape(3)
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")

    # ------------------------------------------------------------------ parameters
    def init_params(self, seed: int) -> dict:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x1A17]))
        u = {k: rng.random(SHAPES[k]) for k in ("W1", "W2", "W3", "b1", "b2", "b3")}   # float64 U(0,1)
        p = {}
        for k in KEYS:
            if k[0] == "W":
                if self.variant == "monotone":
                    eff = u[k] / FAN_IN[k]                      # U(0, 1/fan_in)
                    p[k] = np.log(np.expm1(eff))                # inverse softplus (float64, then cast)
                else:
                    p[k] = (2 * u[k] - 1) / np.sqrt(FAN_IN[k])
            else:
                p[k] = np.zeros(SHAPES[k]) if self.variant == "monotone" else (2 * u[k] - 1) / np.sqrt(FAN_IN[k])
        return {k: np.ascontiguousarray(v, dtype=self.dtype) for k, v in p.items()}

    def effective(self, params: dict) -> dict:
        """Effective weights/biases used by forward/backward (computed once per optimiser step)."""
        e = dict(params)
        if self.variant == "monotone":
            for k in WKEYS:
                e[k] = softplus(params[k])
        e["W1T"], e["W2T"] = np.ascontiguousarray(e["W1"].T), np.ascontiguousarray(e["W2"].T)
        e["w3"] = np.ascontiguousarray(e["W3"][0])
        return e

    def zeros_like_params(self) -> dict:
        return {k: np.zeros(SHAPES[k], dtype=self.dtype) for k in KEYS}

    def param_grads(self, params: dict, geff: dict) -> dict:
        """Map gradients wrt effective weights to gradients wrt stored parameters."""
        g = {k: geff[k] for k in KEYS}
        if self.variant == "monotone":
            for k in WKEYS:
                g[k] = geff[k] * sigmoid(params[k])
        return g

    # ------------------------------------------------------------------ forward / backward
    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.std
        z[..., 2] *= -1
        return z

    def forward(self, eff: dict, x: np.ndarray, cache: bool = False):
        z = self.transform(np.asarray(x, dtype=self.dtype))
        h1 = np.tanh(z @ eff["W1T"] + eff["b1"])
        h2 = np.tanh(h1 @ eff["W2T"] + eff["b2"])
        a = h2 @ eff["w3"] + eff["b3"][0]
        return (a, (z, h1, h2)) if cache else a

    def backward_x(self, eff: dict, h1: np.ndarray, h2: np.ndarray, da: np.ndarray):
        """Backprop da (n,) to the input. Returns dx (n,3) in physical units plus dpre1, dpre2 (for weight grads)."""
        dp2 = (da[:, None] * eff["w3"]) * (1 - h2 * h2)
        dp1 = (dp2 @ eff["W2"]) * (1 - h1 * h1)
        dz = dp1 @ eff["W1"]
        dz[:, 2] *= -1
        return dz / self.std, dp1, dp2

    @staticmethod
    def accumulate_weight_grads(geff: dict, z, h1, h2, da, dp1, dp2) -> None:
        """geff += weight/bias gradients for stacked rows (m,*)."""
        geff["W3"] += (da @ h2)[None, :]
        geff["b3"] += da.sum()
        geff["W2"] += dp2.T @ h1
        geff["b2"] += dp2.sum(0)
        geff["W1"] += dp1.T @ z
        geff["b1"] += dp1.sum(0)

    def backward(self, eff: dict, cache, da: np.ndarray, geff: dict) -> np.ndarray:
        """Full backward for one batch: accumulates into geff, returns dx."""
        z, h1, h2 = cache
        dx, dp1, dp2 = self.backward_x(eff, h1, h2, da)
        self.accumulate_weight_grads(geff, z, h1, h2, da, dp1, dp2)
        return dx

    def zeros_like_eff_grads(self) -> dict:
        return self.zeros_like_params()


class BoundNet:
    """Callable f(x[n,3]) -> a[n] with fixed parameters (compatible with stage0 SubhiSystem)."""

    def __init__(self, net: AccNet, params: dict):
        self.net, self.params = net, params
        self.eff = net.effective(params)

    def __call__(self, x):
        return self.net.forward(self.eff, x).astype(self.net.dtype)


# ---------------------------------------------------------------- helpers
def params_from_subhi_state(state: dict, dtype=np.float32) -> dict:
    """Map a Subhi checkpoint state_dict to the flat stage1 layout (monotone raw weights)."""
    m = {"W1": "layer1.raw_weight", "b1": "layer1.bias", "W2": "layer2.raw_weight", "b2": "layer2.bias",
         "W3": "output_layer.raw_weight", "b3": "output_layer.bias"}
    return {k: np.ascontiguousarray(np.asarray(state[v], dtype=dtype)) for k, v in m.items()}


def n_params(params: dict) -> int:
    return int(sum(v.size for v in params.values()))
