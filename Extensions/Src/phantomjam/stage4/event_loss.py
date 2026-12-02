"""Differentiable event-batch replay and amplification (D) loss with hand-written BPTT.

Canonical D-hat (stage0.replay_np.measured_prediction, version 4, rule R2, derived from dip_rules.car_dip_rule):
  simulated follower speed v[0..len-1] over the event_series window (window_start .. foll_search_end);
  kf = argmin|t - t_fall|; k_cap = k_grid = len-1; no missing data  =>  k_end = len-1;
  start = mean(v[0:kf]);  low = min(v[kf:len]);  depth = start - low;  D_hat = depth / lead_depth.
  (ValueError -> failed event if k_end < k_arr; here: events whose k_arr > len-1 are excluded at build time.)
All index sets are fixed from the event table / recorded time grid, so nothing is data dependent except the
min itself, which is replaced by softmin_tau(v) = -tau * logsumexp(-v/tau) over [kf, len-1]  (tau=0: exact min,
subgradient at the first argmin). "still_falling" does not enter D_hat in the canonical rule, so nothing to mirror.
Approximation: softmin <= min with bias up to tau*log(n_near_min); the hard-min D is returned for diagnostics.

Simulation = Stage-0 replay: v0 recorded, x0 = x_lead[0]-gap[0], a = f([x_lead-x, v_lead-v, v]),
v <- max(v + dt a, 0), x <- x + dt v. Leader series padded with its last value (padded steps are not scored).
Loss = mean_i (log max(D_hat_i, floor) - log D_i)^2 ; clamped events (D_hat < floor) are counted and keep a
straight-through gradient (d log D_hat / d D_hat evaluated at the floor) so the net can leave the clamp.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.replay_np import event_series
from phantomjam.stage1.nets import AccNet

DT = 0.1
TYPES = ("human", "ACC-min", "ACC-max")


@dataclass
class EventBatch:
    controller: str
    dtype: np.dtype
    meta: pd.DataFrame              # event_id, pair_id, run_id, split, D, lead_depth, window_start, search_end
    XL: np.ndarray                  # (Lmax, n) leader position
    VL: np.ndarray                  # (Lmax, n) leader speed
    x0: np.ndarray
    v0: np.ndarray
    lens: np.ndarray                # (n,) samples
    kf: np.ndarray                  # (n,) fall-start index
    lead_depth: np.ndarray
    D: np.ndarray
    excluded: list = field(default_factory=list)   # [(event_id, pair_id, reason)]
    V_rec: np.ndarray | None = None  # (Lmax, n) recorded follower speed (tests / diagnostics)

    def __len__(self):
        return len(self.lens)

    def subset(self, idx) -> "EventBatch":
        idx = np.asarray(idx, dtype=int)
        lens = self.lens[idx]
        L = int(lens.max())
        return EventBatch(self.controller, self.dtype, self.meta.iloc[idx].reset_index(drop=True),
                          np.ascontiguousarray(self.XL[:L, idx]), np.ascontiguousarray(self.VL[:L, idx]),
                          self.x0[idx], self.v0[idx], lens, self.kf[idx], self.lead_depth[idx], self.D[idx], [],
                          None if self.V_rec is None else np.ascontiguousarray(self.V_rec[:L, idx]))


def build_event_batch(pairs: pd.DataFrame, rows: pd.DataFrame, controller: str, dtype=np.float32,
                      require_D: bool = True) -> EventBatch:
    """rows: event-table rows (one per pair). Keeps scored & D notna rows of `controller` when require_D."""
    r = rows[rows.controller_type.astype(str) == controller]
    if require_D:
        r = r[r.scored.astype(bool) & r.D.notna()]
    r = r.reset_index(drop=True)
    frames, keep, excluded = [], [], []
    for i, ev in r.iterrows():
        try:
            f = event_series(pairs, ev)
            t = f.t.to_numpy(float)
            kf = int(np.argmin(abs(t - ev.t_fall)))
            ka = int(np.argmin(abs(t - float(ev.t_arr3))))
            if kf < 1:
                raise ValueError("fall start at first sample (empty start window)")
            if ka > len(f) - 1:
                raise ValueError("search ends before the leader's arrival (canonical replay fails too)")
            frames.append((f, kf))
            keep.append(i)
        except (ValueError, KeyError) as exc:
            excluded.append((str(ev.event_id), int(ev.pair_id), str(exc)))
    r = r.iloc[keep].reset_index(drop=True)
    n = len(frames)
    if n == 0:
        z = np.zeros((1, 0), dtype)
        return EventBatch(controller, np.dtype(dtype), r, z, z, np.zeros(0, dtype), np.zeros(0, dtype),
                          np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0), excluded)
    lens = np.array([len(f) for f, _ in frames])
    L = int(lens.max())
    XL = np.zeros((L, n), dtype)
    VL = np.zeros((L, n), dtype)
    VR = np.zeros((L, n), dtype)
    for j, (f, _) in enumerate(frames):
        m = len(f)
        XL[:m, j], VL[:m, j], VR[:m, j] = f.x_lead, f.v_lead, f.v
        XL[m:, j], VL[m:, j], VR[m:, j] = f.x_lead.iloc[-1], f.v_lead.iloc[-1], f.v.iloc[-1]
    x0 = np.array([f.x_lead.iloc[0] - f.gap.iloc[0] for f, _ in frames], dtype)
    v0 = np.array([f.v.iloc[0] for f, _ in frames], dtype)
    meta = pd.DataFrame({"event_id": r.event_id.astype(str), "pair_id": r.pair_id.astype(int),
                         "run_id": r.run_id.astype(str), "split": r.split.astype(str),
                         "window_start": r.window_start.astype(float), "search_end": r.foll_search_end.astype(float)})
    return EventBatch(controller, np.dtype(dtype), meta, XL, VL, x0, v0, lens,
                      np.array([k for _, k in frames]), r.lead_depth.to_numpy(float), r.D.to_numpy(float),
                      excluded, VR)


def simulate(net: AccNet, eff: dict, b: EventBatch, cache: bool = False):
    """Forward replay. Returns V (L,n) [and cache]."""
    dtype = net.dtype
    L, n = b.XL.shape
    dtf, zero = dtype.type(DT), dtype.type(0)
    m0, m1, m2 = net.mean
    s0, s1, s2 = net.std
    W1T, W2T, w3, b1, b2, b3 = eff["W1T"], eff["W2T"], eff["w3"], eff["b1"], eff["b2"], eff["b3"][0]
    XL, VL = b.XL.astype(dtype, copy=False), b.VL.astype(dtype, copy=False)
    V = np.empty((L, n), dtype)
    x, v = b.x0.astype(dtype).copy(), b.v0.astype(dtype).copy()
    V[0] = v
    if cache:
        Z = np.empty((L - 1, n, 3), dtype)
        H1 = np.empty((L - 1, n, 64), dtype)
        H2 = np.empty((L - 1, n, 64), dtype)
        MASK = np.empty((L - 1, n), dtype)
    for k in range(L - 1):
        z = Z[k] if cache else np.empty((n, 3), dtype)
        z[:, 0] = ((XL[k] - x) - m0) / s0
        z[:, 1] = ((VL[k] - v) - m1) / s1
        z[:, 2] = -((v - m2) / s2)
        h1 = np.tanh(z @ W1T + b1)
        h2 = np.tanh(h1 @ W2T + b2)
        a = h2 @ w3 + b3
        u = v + dtf * a
        if cache:
            H1[k], H2[k], MASK[k] = h1, h2, u >= zero
        v = np.maximum(u, zero)
        x = x + dtf * v
        V[k + 1] = v
    return (V, (Z, H1, H2, MASK)) if cache else V


def _windows(b: EventBatch):
    L, n = b.XL.shape
    k = np.arange(L)[:, None]
    P = (k < b.kf[None, :])                                  # start-level window [0, kf)
    M = (k >= b.kf[None, :]) & (k < b.lens[None, :])         # search window [kf, len)
    return P, M


def depth_terms(V: np.ndarray, b: EventBatch, tau: float):
    """(start, low_soft, low_hard, w) in float64; w = d low_soft / d V on the search window (L,n)."""
    V = V.astype(np.float64)
    P, M = _windows(b)
    start = (V * P).sum(0) / b.kf
    Vm = np.where(M, V, np.inf)
    low_hard = Vm.min(0)
    if tau > 0:
        A = np.where(M, -V / tau, -np.inf)
        mx = A.max(0)
        E = np.exp(A - mx)
        S = E.sum(0)
        low = -tau * (mx + np.log(S))
        w = E / S
    else:
        low = low_hard
        w = np.zeros_like(V)
        w[np.argmin(Vm, axis=0), np.arange(V.shape[1])] = 1.0
    return start, low, low_hard, w


def event_loss(net: AccNet, eff: dict, b: EventBatch, tau: float = 0.05, geff: dict | None = None,
               scale: float = 1.0, floor: float = 1e-3, detail: bool = False) -> dict:
    """Mean over events of (log max(D_hat,floor) - log D)^2; accumulates scale*dL/dparams (effective space) in geff."""
    n = len(b)
    if n == 0:
        return {"loss": float("nan"), "n": 0, "n_clamped": 0, "n_nonfinite": 0}
    grad = geff is not None
    if grad:
        V, (Z, H1, H2, MASK) = simulate(net, eff, b, cache=True)
    else:
        V = simulate(net, eff, b)
    start, low, low_hard, w = depth_terms(V, b, tau)
    Dh = (start - low) / b.lead_depth
    Dh_hard = (start - low_hard) / b.lead_depth
    finite = np.isfinite(Dh)
    n_nonfinite = int((~finite).sum())
    clamped = finite & (Dh < floor)
    Dc = np.where(finite, np.maximum(Dh, floor), floor)
    resid = np.log(Dc) - np.log(b.D)
    per = np.where(finite, resid ** 2, 0.0)
    loss = float(per.sum() / n)
    out = {"loss": loss, "n": n, "n_clamped": int(clamped.sum()), "n_nonfinite": n_nonfinite}
    if detail:
        out.update(D_hat_soft=Dh, D_hat_hard=Dh_hard, per_event=per)
    if not grad:
        return out
    dDh = np.where(finite, 2.0 * resid / Dc / n, 0.0)               # dL/dD_hat (straight-through when clamped)
    c = dDh / b.lead_depth                                          # dL/d depth
    P, M = _windows(b)
    gdir = c[None, :] * (P / b.kf[None, :] - M * w)                 # dL/dV[k] (L,n), float64
    gdir[0] = 0.0                                                   # V[0] is the recorded initial state
    gdir *= scale
    dtype = net.dtype
    gdir = gdir.astype(dtype)
    dtf = dtype.type(DT)
    L = V.shape[0]
    carry_x = np.zeros(n, dtype)
    carry_v = np.zeros(n, dtype)
    for k in range(L - 2, -1, -1):
        gx = carry_x
        gv = carry_v + gdir[k + 1]
        gv = gv + dtf * gx
        gu = gv * MASK[k]
        da = dtf * gu
        dx, dp1, dp2 = net.backward_x(eff, H1[k], H2[k], da)
        net.accumulate_weight_grads(geff, Z[k], H1[k], H2[k], da, dp1, dp2)
        carry_x = gx - dx[:, 0]
        carry_v = gu - dx[:, 1] + dx[:, 2]
    return out
