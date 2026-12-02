"""Per-controller GRU acceleration model with hand-written BPTT (PyTorch GRU conventions), plus a gap barrier option.

Cell (PyTorch nn.GRU, gate order r, z, n; weight_ih (3H,3), weight_hh (3H,H), bias_ih (3H), bias_hh (3H)):
    r  = sigmoid(Wir x + bir + Whr h + bhr)
    z  = sigmoid(Wiz x + biz + Whz h + bhz)
    n  = tanh   (Win x + bin + r * (Whn h + bhn))
    h' = (1 - z) * n + z * h
Head: a = Wo h' + bo (Linear H -> 1).   Input x = standardised [gap, dv, v] with the THIRD INPUT NEGATED (same
per-controller transform as stage1 AccNet.transform).

Parameter count: 3H*3 (Wih) + 3H*H (Whh) + 3H (bih) + 3H (bhh) + H (Wo) + 1 (bo) = 3H^2 + 16H + 1  (H=36: 4465).
Init: every tensor U(-1/sqrt(H), 1/sqrt(H)) (PyTorch default for nn.GRU and for the head, whose fan_in is H);
numpy Generator seeded from (seed, 0x6A17), draw order Wih, Whh, bih, bhh, Wo, bo.

Training semantics (see stage2.train):
  one-step acc loss: window of L recorded samples (current last), hidden state ZERO at window start, recorded inputs,
      MSE of the LAST output vs recorded acceleration. Rows need L-1 contiguous recorded predecessors (min_run).
  rollout: the hidden state is warm-started by running the GRU (from zero) over the L-1 RECORDED prehistory samples
      preceding the rollout start; afterwards inputs are the simulated states. BPTT covers the prehistory too (the weights
      shape the warm-up state), but there is no gradient into recorded inputs.
  rollout loss = stage1 form 0.5*(mean speed err^2 + mean gap err^2) [+ gap_barrier_weight * barrier], see `barrier_terms`.
Replay: BoundGRU implements init_state(pre) / step(state, x, c) of stage2.replay_state; state = hidden h (n, H).
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage1.nets import sigmoid
from phantomjam.stage2 import data as D2

GKEYS = ("Wih", "Whh", "bih", "bhh", "Wo", "bo")
TYPES3 = 3


def gru_shapes(H: int) -> dict:
    return {"Wih": (3 * H, 3), "Whh": (3 * H, H), "bih": (3 * H,), "bhh": (3 * H,), "Wo": (1, H), "bo": (1,)}


def gru_n_params(H: int) -> int:
    return 3 * H * H + 16 * H + 1


# ---------------------------------------------------------------------------------------------- barrier helpers
def barrier_terms(gaps: np.ndarray, smin, gs, dtype):
    """gaps (nsc, n) simulated gaps at the scored steps. Returns (viol = relu(smin - gap), barrier = mean(viol^2)/gs^2)."""
    viol = np.maximum(dtype.type(smin) - gaps, dtype.type(0))
    return viol, float(np.mean(viol * viol) / (gs * gs))


# ---------------------------------------------------------------------------------------------- GRU cell
def cell_fwd(eff: dict, x, h, want_cache=False):
    H = h.shape[1]
    gi = x @ eff["WihT"] + eff["bih"]
    gh = h @ eff["WhhT"] + eff["bhh"]
    r = sigmoid(gi[:, :H] + gh[:, :H])
    z = sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
    ghn = gh[:, 2 * H:]
    nn = np.tanh(gi[:, 2 * H:] + r * ghn)
    h2 = (1 - z) * nn + z * h
    return (h2, (x, h, r, z, nn, ghn)) if want_cache else h2


def cell_bwd(eff: dict, cache, dh2, geff: dict, need_dx=True):
    """Backprop through one step; accumulates Wih/Whh/bih/bhh grads into geff. Returns (dx or None, dh_prev)."""
    x, h, r, z, nn, ghn = cache
    H = h.shape[1]
    dnn_pre = dh2 * (1 - z) * (1 - nn * nn)
    dz_pre = dh2 * (h - nn) * z * (1 - z)
    dr_pre = dnn_pre * ghn * r * (1 - r)
    dgi = np.concatenate([dr_pre, dz_pre, dnn_pre], axis=1)
    dgh = np.concatenate([dr_pre, dz_pre, dnn_pre * r], axis=1)
    geff["Wih"] += dgi.T @ x
    geff["Whh"] += dgh.T @ h
    geff["bih"] += dgi.sum(0)
    geff["bhh"] += dgh.sum(0)
    dh_prev = dh2 * z + dgh @ eff["Whh"]
    dx = dgi @ eff["Wih"] if need_dx else None
    return dx, dh_prev


# ---------------------------------------------------------------------------------------------- model
class GRUModel:
    kind = "gru"
    variant = "unconstrained"

    def __init__(self, mean, std, dtype=np.float32, L=30, hidden=36, gap_barrier_weight=0.0, gap_barrier_smin=2.0, **_):
        self.dtype, self.L, self.hidden = np.dtype(dtype), int(L), int(hidden)
        if self.L < 1 or self.hidden < 1:
            raise ValueError("L and hidden must be >= 1")
        self.mean = np.asarray(mean, dtype=self.dtype).reshape(3)
        self.std = np.asarray(std, dtype=self.dtype).reshape(3)
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")
        self.shapes = gru_shapes(self.hidden)
        self.prehist = self.min_run = self.L - 1
        self.gap_barrier_weight, self.gap_barrier_smin = float(gap_barrier_weight), float(gap_barrier_smin)
        self.last_terms = None

    def n_params(self) -> int:
        return int(sum(int(np.prod(s)) for s in self.shapes.values()))

    def init_params(self, seed):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x6A17]))
        bound = 1.0 / np.sqrt(self.hidden)
        return {k: np.ascontiguousarray((2 * rng.random(self.shapes[k]) - 1) * bound, dtype=self.dtype) for k in GKEYS}

    def effective(self, params):
        e = dict(params)
        e["WihT"], e["WhhT"] = np.ascontiguousarray(params["Wih"].T), np.ascontiguousarray(params["Whh"].T)
        e["wo"] = np.ascontiguousarray(params["Wo"][0])
        return e

    def zeros_like_params(self):
        return {k: np.zeros(self.shapes[k], dtype=self.dtype) for k in GKEYS}

    def param_grads(self, params, geff):
        return {k: geff[k] for k in GKEYS}

    # ---- inputs
    def transform(self, x):
        z = (np.asarray(x, dtype=self.dtype) - self.mean) / self.std
        z[..., 2] *= -1
        return z

    def zero_state(self, n):
        return np.zeros((n, self.hidden), self.dtype)

    # ---- one-step acc loss on windows
    def draw_idx(self, prep, rng, bs):
        valid = prep.valid_idx("train", self.min_run)
        return valid[rng.integers(0, len(valid), size=bs)]

    def acc_batch(self, prep, split, idx):
        return D2.gather_windows(prep.X[split], idx, self.L), prep.y[split][idx]

    def _run_window(self, eff, win, want_cache=False):
        Z = self.transform(win)                                     # (n, L, 3)
        h = self.zero_state(Z.shape[0])
        caches = []
        for t in range(Z.shape[1]):
            if want_cache:
                h, c = cell_fwd(eff, np.ascontiguousarray(Z[:, t]), h, True)
                caches.append(c)
            else:
                h = cell_fwd(eff, np.ascontiguousarray(Z[:, t]), h)
        a = h @ eff["wo"] + eff["bo"][0]
        return (a, h, caches) if want_cache else a

    def predict(self, eff, batch):
        return self._run_window(eff, batch[0])

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        win, y = batch
        if geff is None:
            return float(np.mean((self._run_window(eff, win) - y) ** 2))
        a, h, caches = self._run_window(eff, win, True)
        diff = a - y
        loss = float(np.mean(diff * diff))
        da = diff * self.dtype.type(2.0 * scale / len(diff))
        geff["Wo"] += (da @ h)[None, :]
        geff["bo"] += da.sum()
        dh = da[:, None] * eff["wo"]
        for t in range(len(caches) - 1, -1, -1):
            _, dh = cell_bwd(eff, caches[t], dh, geff, need_dx=False)
        return loss

    # ---- rollout
    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        dtype, P = self.dtype, self.prehist
        T = P + horizon + 1
        if seg.shape[1] < T:
            raise ValueError("segments shorter than (L-1)+horizon+1")
        XT, VT, XL, VL = (np.ascontiguousarray(seg[i, :T], dtype=dtype) for i in range(4))
        n = XT.shape[1]
        dtf, zero = dtype.type(dt), dtype.type(0)
        gs, ss = dtype.type(float(self.std[0])), dtype.type(float(self.std[2]))
        TG = XL - XT
        m0, m1, m2 = self.mean
        s0, s1, s2 = self.std
        wo, bo = eff["wo"], eff["bo"][0]
        grad = geff is not None
        nsc = horizon - warmup
        wb, smin = self.gap_barrier_weight, self.gap_barrier_smin
        # ---- warm-start over the recorded prehistory
        h = self.zero_state(n)
        pcache = []
        for r in range(P):
            xin = np.empty((n, 3), dtype)
            xin[:, 0] = ((XL[r] - XT[r]) - m0) / s0
            xin[:, 1] = ((VL[r] - VT[r]) - m1) / s1
            xin[:, 2] = -((VT[r] - m2) / s2)
            if grad:
                h, c = cell_fwd(eff, xin, h, True)
                pcache.append(c)
            else:
                h = cell_fwd(eff, xin, h)
        if grad:
            CACHE, HOUT = [], []
            MASK = np.empty((horizon, n), dtype)
        EV = np.empty((max(nsc, 0), n), dtype)
        EG = np.empty((max(nsc, 0), n), dtype)
        GAP = np.empty((max(nsc, 0), n), dtype)
        x, v = XT[P].copy(), VT[P].copy()
        for k in range(horizon):
            r = P + k
            xin = np.empty((n, 3), dtype)
            xin[:, 0] = ((XL[r] - x) - m0) / s0
            xin[:, 1] = ((VL[r] - v) - m1) / s1
            xin[:, 2] = -((v - m2) / s2)
            if grad:
                h, c = cell_fwd(eff, xin, h, True)
                CACHE.append(c)
                HOUT.append(h)
            else:
                h = cell_fwd(eff, xin, h)
            a = h @ wo + bo
            pre = v + dtf * a
            if grad:
                MASK[k] = pre >= zero
            v = np.maximum(pre, zero)
            x = x + dtf * v
            if k >= warmup:
                EV[k - warmup] = (v - VT[r + 1]) / ss
                EG[k - warmup] = ((XL[r + 1] - x) - TG[r + 1]) / gs
                GAP[k - warmup] = XL[r + 1] - x
        roll = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
        viol, bar = (barrier_terms(GAP, smin, gs, dtype) if wb != 0.0 else (None, 0.0))
        loss = roll + wb * bar if wb != 0.0 else roll
        self.last_terms = (roll, bar)
        if not grad:
            return loss
        N = dtype.type(nsc * n)
        cv = dtype.type(scale) / (ss * N)
        cx = -dtype.type(scale) / (gs * N)
        cb = dtype.type(2.0 * scale * wb) / (gs * gs * N) if wb != 0.0 else None
        carry_x = np.zeros(n, dtype)
        carry_v = np.zeros(n, dtype)
        carry_h = np.zeros((n, self.hidden), dtype)
        gWo = np.zeros(self.hidden, dtype)
        gbo = dtype.type(0)
        for k in range(horizon - 1, -1, -1):
            gx, gv = carry_x, carry_v
            if k >= warmup:
                gx = gx + cx * EG[k - warmup]
                if cb is not None:
                    gx = gx + cb * viol[k - warmup]
                gv = gv + cv * EV[k - warmup]
            gv = gv + dtf * gx
            gu = gv * MASK[k]
            da = dtf * gu
            gWo += da @ HOUT[k]
            gbo += da.sum()
            dh = carry_h + da[:, None] * wo
            dz, carry_h = cell_bwd(eff, CACHE[k], dh, geff)
            carry_x = gx - dz[:, 0] / s0
            carry_v = gu - dz[:, 1] / s1 - dz[:, 2] / s2
        geff["Wo"] += gWo[None, :]
        geff["bo"] += gbo
        for r in range(P - 1, -1, -1):                      # weights also shape the recorded-history warm-up
            _, carry_h = cell_bwd(eff, pcache[r], carry_h, geff, need_dx=False)
        return loss

    def bound(self, params):
        return BoundGRU(self, params)

    def meta(self):
        return {"model": "gru", "variant": "unconstrained", "history_len": self.L, "hidden": self.hidden,
                "n_params": self.n_params(), "gap_barrier_weight": self.gap_barrier_weight,
                "gap_barrier_smin": self.gap_barrier_smin}


class BoundGRU:
    """Stateful system component: state = hidden vector (n, H). init_state runs the GRU over the last L-1 recorded
    prehistory samples (raw [gap, dv, v], oldest first; cold-start padding is applied upstream by build_prehistory)."""

    def __init__(self, model: GRUModel, params: dict):
        self.model, self.eff = model, model.effective(params)
        self.dtype, self.hist_len = model.dtype, model.L - 1

    def init_state(self, pre):
        h = np.asarray(pre["hist"])
        P = self.model.L - 1
        if h.shape[1] < P:
            raise ValueError("prehistory shorter than L-1")
        h = h[:, h.shape[1] - P:, :]
        Z = self.model.transform(h)
        st = self.model.zero_state(Z.shape[0])
        for t in range(P):
            st = cell_fwd(self.eff, np.ascontiguousarray(Z[:, t]), st)
        return st

    def step(self, state, x, c=None):
        z = self.model.transform(np.asarray(x, dtype=self.dtype))
        h2 = cell_fwd(self.eff, z, state).astype(self.dtype, copy=False)
        a = (h2 @ self.eff["wo"] + self.eff["bo"][0]).astype(self.dtype)
        return a, h2

