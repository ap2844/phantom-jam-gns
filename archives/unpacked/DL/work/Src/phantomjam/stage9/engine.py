"""Stage 9 (runs in WSL with GPU torch): batched-ensemble trainer.

M independent models (any mix of seeds x controller types x vehicles) are trained SIMULTANEOUSLY: parameters are stacked over a
leading model axis and evaluated with bmm; the summed loss has block-diagonal gradients so Adam (elementwise) and the
per-model gradient clipping reproduce M independent trainings. Every model draws its OWN batches (own slot data, own random
indices) every step. The whole training step (forward, rollout, backward, clip, Adam) is captured in one CUDA graph.

Semantics copied from stage8/torch_train.py (itself Stage-1 / Subhi semantics): acc MSE + rollout loss
(0.5*(mean speed err^2 + mean gap err^2) over steps >= warmup, errors scaled by input_std[2], input_std[0]), Adam, clip 10,
300 steps/epoch, selection on val_total with patience, optional epoch-0 (parent) candidate.
History models (L>1) follow stage2 U-hist / stage3 semantics: the first L-1 window samples of a rollout are RECORDED, later ones
are the simulated states; acc rows need L-1 contiguous recorded predecessors.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from phantomjam.stage8 import torch_train as tt

try:  # torch 2.14 routes some ops (bmm outer product, ...) to triton kernels; no C compiler headers in this WSL -> disable
    from torch._native import registry as _nreg
    _nreg.deregister_op_overrides(disable_dsl_names=["triton", "cutedsl", "helion"])
except Exception as _e:  # pragma: no cover
    print("could not disable native overrides:", _e)

_CONST = {}


def const(name, vals, dev):
    key = (name, str(dev))
    if key not in _CONST:
        _CONST[key] = torch.tensor(vals, dtype=torch.float32, device=dev)
    return _CONST[key]


DT = 0.1
VEHICLES = tt.VEHICLES
VEH_IDX = {v: i for i, v in enumerate(VEHICLES)}
COLS = tt.INPUT_COLUMNS


def run_lengths(frame: pd.DataFrame, dt: float = DT, tol: float = 1e-3) -> np.ndarray:
    """run[i] = number of consecutive predecessors of row i in the same (run_id, chunk_id) on the dt grid (stage2.data copy)."""
    codes = pd.factorize(frame["run_id"].astype(str).to_numpy() + "|" + frame["chunk_id"].astype(str).to_numpy())[0]
    if (np.diff(codes) != 0).sum() + 1 != codes.max() + 1:
        raise ValueError("chunk rows are not contiguous in the frame")
    t = frame["t"].to_numpy(float)
    n = len(t)
    ok = np.zeros(n, bool)
    ok[1:] = (codes[1:] == codes[:-1]) & (np.abs(np.diff(t) - dt) < tol)
    idx = np.arange(n)
    last_break = np.maximum.accumulate(np.where(~ok, idx, 0))
    return (idx - last_break).astype(np.int64)


def veh_index(frame: pd.DataFrame) -> np.ndarray:
    return frame["follower_vehicle"].astype(str).map(VEH_IDX).to_numpy(np.int64)


def chunk_list(frame: pd.DataFrame, seg_len: int, dt: float = DT):
    """tt.make_chunks (same filters / order) + the follower vehicle index of each chunk."""
    chunks, vehs = [], []
    for _, g in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        g = g.sort_values("t")
        if len(g) < seg_len:
            continue
        if not np.allclose(np.diff(g["t"].to_numpy(dtype=np.float32)), dt, atol=0.02):
            continue
        chunks.append(g[tt.ROLLOUT_COLUMNS].to_numpy(dtype=np.float32))
        vehs.append(int(VEH_IDX[str(g["follower_vehicle"].iloc[0])]))
    return chunks, vehs


def fixed_segments(chunks, vehs, seg_len, count=256):
    """tt.fixed_segments (identical selection) that also returns the vehicle index of every selected segment."""
    cand, cv = [], []
    for chunk, v in zip(chunks, vehs):
        last_start = len(chunk) - seg_len
        if last_start < 0:
            continue
        for start in np.linspace(0, last_start, num=min(4, last_start + 1), dtype=int):
            cand.append(chunk[start:start + seg_len])
            cv.append(v)
    if not cand:
        raise ValueError("No valid rollout segments in validation data")
    if len(cand) > count:
        idx = np.linspace(0, len(cand) - 1, count, dtype=int)
        cand, cv = [cand[i] for i in idx], [cv[i] for i in idx]
    return np.stack(cand), np.asarray(cv, np.int64)


class SlotData:
    """Train/val data of one fit slot (a type, or a (type, vehicle) slice), numpy side."""

    def __init__(self, name, train, val, mean, std, L=1, H=80, nseg=256):
        P = L - 1
        self.name, self.L, self.seg_len = name, L, P + H + 1
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.Xtr = train[COLS].to_numpy(np.float32)
        self.ytr = train["a"].to_numpy(np.float32)
        self.vtr = veh_index(train)
        self.Xv = val[COLS].to_numpy(np.float32)
        self.yv = val["a"].to_numpy(np.float32)
        self.vv = veh_index(val)
        self.valid_tr = np.flatnonzero(run_lengths(train) >= P)
        self.valid_v = np.flatnonzero(run_lengths(val) >= P)
        self.chunks, self.chunk_veh = chunk_list(train, self.seg_len)
        vc, vcv = chunk_list(val, self.seg_len)
        self.seg_v, self.seg_v_veh = fixed_segments(vc, vcv, self.seg_len, nseg)
        self.train_rows, self.val_rows = len(train), len(val)


class Pool:
    """All slots concatenated on the device."""

    def __init__(self, slots: list, device, L=1):
        self.slots, self.dev, self.L = slots, device, L
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        i64 = torch.int64
        S = len(slots)
        ntr = np.array([len(s.Xtr) for s in slots])
        nv = np.array([len(s.Xv) for s in slots])
        self.tr_off = np.concatenate([[0], np.cumsum(ntr)[:-1]])
        self.v_off = np.concatenate([[0], np.cumsum(nv)[:-1]])
        self.Xtr = t(np.concatenate([s.Xtr for s in slots]))
        self.ytr = t(np.concatenate([s.ytr for s in slots]))
        self.vtr = t(np.concatenate([s.vtr for s in slots]), i64)
        self.Xv = t(np.concatenate([s.Xv for s in slots]))
        self.yv = t(np.concatenate([s.yv for s in slots]))
        self.vv = t(np.concatenate([s.vv for s in slots]), i64)
        # valid acc rows (global indices) concatenated
        vl = np.array([len(s.valid_tr) for s in slots])
        self.valid_len = t(vl, i64)
        self.valid_off = t(np.concatenate([[0], np.cumsum(vl)[:-1]]), i64)
        self.valid_cat = t(np.concatenate([s.valid_tr + self.tr_off[i] for i, s in enumerate(slots)]), i64)
        # validation acc rows padded (S, maxV) + mask
        mv = max(len(s.valid_v) for s in slots)
        vidx = np.full((S, mv), L - 1, np.int64)
        vmask = np.zeros((S, mv), np.float32)
        for i, s in enumerate(slots):
            vidx[i, :len(s.valid_v)] = s.valid_v + self.v_off[i]
            vmask[i, :len(s.valid_v)] = 1.0
        self.vidx, self.vmask = t(vidx, i64), t(vmask)
        self.vcount = self.vmask.sum(1)
        # rollout chunks
        cl = [np.array([len(c) for c in s.chunks], np.int64) for s in slots]
        allc = [c for s in slots for c in s.chunks]
        self.chunk_len = t(np.concatenate(cl), i64)
        offs = np.concatenate([[0], np.cumsum(np.concatenate(cl))[:-1]])
        self.chunk_off = t(offs, i64)
        self.chunk_cat = t(np.concatenate([c[:, :4] for c in allc]))
        self.chunk_row_veh = t(np.concatenate([np.full(len(c), v) for s in slots for c, v in zip(s.chunks, s.chunk_veh)]), i64)
        nc = np.array([len(c) for c in cl])
        self.nchunks = t(nc, i64)
        self.chunk_start = t(np.concatenate([[0], np.cumsum(nc)[:-1]]), i64)
        # validation segments padded (S, nseg, T, 4)
        T = slots[0].seg_len
        ns = max(len(s.seg_v) for s in slots)
        sv = np.zeros((S, ns, T, 4), np.float32)
        sm = np.zeros((S, ns), np.float32)
        svv = np.zeros((S, ns), np.int64)
        for i, s in enumerate(slots):
            n = len(s.seg_v)
            sv[i, :n] = s.seg_v[:, :, :4]
            sm[i, :n] = 1.0
            svv[i, :n] = s.seg_v_veh
        self.seg_v, self.seg_mask, self.seg_v_veh = t(sv), t(sm), t(svv, i64)
        self.seg_w = self.seg_mask / self.seg_mask.sum(1, keepdim=True)
        self.mean = t(np.stack([s.mean for s in slots]))
        self.std = t(np.stack([s.std for s in slots]))
        self.T = T

    def sample_epoch(self, slot_of: torch.Tensor, spe: int, B: int, S: int, gen: torch.Generator):
        """(spe, M, B) global acc-row ids and (spe, M, S) global segment start ids, independent per model."""
        dev, M = self.dev, len(slot_of)
        vl = self.valid_len[slot_of][None, :, None]
        r = (torch.rand(spe, M, B, generator=gen, device=dev) * vl).long()
        r = torch.minimum(r, vl - 1)
        rows = self.valid_cat[self.valid_off[slot_of][None, :, None] + r]
        j = (torch.rand(spe, M, S, generator=gen, device=dev) * self.nchunks[slot_of][None, :, None]).long()
        j = torch.minimum(j, self.nchunks[slot_of][None, :, None] - 1) + self.chunk_start[slot_of][None, :, None]
        ln = self.chunk_len[j]
        start = (torch.rand(spe, M, S, generator=gen, device=dev) * (ln - (self.T - 1)).float()).long()
        start = torch.minimum(start, ln - self.T)
        segs = self.chunk_off[j] + start
        return rows, segs


# ===================================================================== models (stacked over the model axis M)
def _unif(g, shape, bound):
    return (torch.rand(*shape, generator=g) * 2 - 1) * bound


class MLPEns:
    """3-64-64-1 tanh MLP, nn.Linear default init, z = (x-mean)/std * [1,1,-1]; window length 1."""
    L = 1
    uses_vehicle = False

    def init_params(self, seeds):
        out = {k: [] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        for s in seeds:
            g = torch.Generator().manual_seed(int(s))
            for (w, b, fi, fo) in (("W1", "b1", 3, 64), ("W2", "b2", 64, 64), ("W3", "b3", 64, 1)):
                bd = 1.0 / math.sqrt(fi)
                out[w].append(_unif(g, (fi, fo), bd))               # stored (in, out)
                out[b].append(_unif(g, (1, fo), bd))
        return {k: torch.stack(v) for k, v in out.items()}

    def from_numpy(self, plist):
        """list of dicts with torch layout W1 (64,3) b1 (64,) ... -> stacked (in,out) layout."""
        r = lambda k, tr: torch.stack([torch.as_tensor(p[k]).T if tr else torch.as_tensor(p[k])[None, :] for p in plist])
        return {"W1": r("W1", True), "b1": r("b1", False), "W2": r("W2", True), "b2": r("b2", False),
                "W3": r("W3", True), "b3": r("b3", False)}

    def pred(self, P, z, veh):
        """z (M,N,L,3) standardised+signed -> (M,N)."""
        x = z[:, :, 0, :]
        h = torch.tanh(torch.baddbmm(P["b1"], x, P["W1"]))
        h = torch.tanh(torch.baddbmm(P["b2"], h, P["W2"]))
        return torch.baddbmm(P["b3"], h, P["W3"]).squeeze(-1)

    def export(self, P, m):
        g = lambda t: t[m].detach().cpu().numpy().astype(np.float32)
        return {"W1": g(P["W1"]).T.copy(), "b1": g(P["b1"])[0], "W2": g(P["W2"]).T.copy(), "b2": g(P["b2"])[0],
                "W3": g(P["W3"]).T.copy(), "b3": g(P["b3"])[0]}

    def n_params(self):
        return 3 * 64 + 64 + 64 * 64 + 64 + 64 + 1


class TransformerEns:
    """Small causal transformer over the last L samples of standardised [gap, dv, -v] (+ learned positional and optional
    vehicle embedding added to every token); pre-LN blocks, tanh-GELU feed-forward, linear head on the last position."""
    uses_vehicle = True

    def __init__(self, L=30, d=32, layers=2, heads=2, ff=64, vehicle=True):
        self.L, self.d, self.nl, self.H, self.ff, self.vehicle = L, d, layers, heads, ff, vehicle
        self.uses_vehicle = bool(vehicle)

    def init_params(self, seeds):
        L, d, ff = self.L, self.d, self.ff
        per = []
        for s in seeds:
            g = torch.Generator().manual_seed(int(s))
            p = {}
            p["Win"], p["bin"] = _unif(g, (3, d), 1 / math.sqrt(3)), _unif(g, (1, d), 1 / math.sqrt(3))
            p["pos"] = torch.randn(L, d, generator=g) * 0.02
            if self.vehicle:
                p["vemb"] = torch.randn(4, d, generator=g) * 0.02
            for l in range(self.nl):
                p[f"g1_{l}"], p[f"be1_{l}"] = torch.ones(1, d), torch.zeros(1, d)
                p[f"Wqkv_{l}"], p[f"bqkv_{l}"] = _unif(g, (d, 3 * d), 1 / math.sqrt(d)), _unif(g, (1, 3 * d), 1 / math.sqrt(d))
                p[f"Wo_{l}"], p[f"bo_{l}"] = _unif(g, (d, d), 1 / math.sqrt(d)), _unif(g, (1, d), 1 / math.sqrt(d))
                p[f"g2_{l}"], p[f"be2_{l}"] = torch.ones(1, d), torch.zeros(1, d)
                p[f"Wf1_{l}"], p[f"bf1_{l}"] = _unif(g, (d, ff), 1 / math.sqrt(d)), _unif(g, (1, ff), 1 / math.sqrt(d))
                p[f"Wf2_{l}"], p[f"bf2_{l}"] = _unif(g, (ff, d), 1 / math.sqrt(ff)), _unif(g, (1, d), 1 / math.sqrt(ff))
            p["gf"], p["bef"] = torch.ones(1, d), torch.zeros(1, d)
            p["Wh"], p["bh"] = _unif(g, (d, 1), 1 / math.sqrt(d)), _unif(g, (1, 1), 1 / math.sqrt(d))
            per.append(p)
        return {k: torch.stack([p[k] for p in per]) for k in per[0]}

    @staticmethod
    def _ln(x, g, b):
        # x (M,R,d), g/b (M,1,d)
        return F.layer_norm(x, (x.shape[-1],), eps=1e-5) * g + b

    def pred(self, P, z, veh):
        M, N, L, _ = z.shape
        d, H = self.d, self.H
        h = torch.baddbmm(P["bin"], z.reshape(M, N * L, 3), P["Win"]).view(M, N, L, d) + P["pos"][:, None, :, :]
        if self.vehicle:
            ar = torch.arange(M, device=z.device)[:, None]
            h = h + P["vemb"][ar, veh][:, :, None, :]
        h = h.reshape(M, N * L, d)
        for l in range(self.nl):
            x = self._ln(h, P[f"g1_{l}"], P[f"be1_{l}"])
            qkv = torch.baddbmm(P[f"bqkv_{l}"], x, P[f"Wqkv_{l}"]).view(M * N, L, 3, H, d // H)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)                       # (MN,H,L,dh)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(M, N * L, d)
            h = h + torch.baddbmm(P[f"bo_{l}"], a, P[f"Wo_{l}"])
            x = self._ln(h, P[f"g2_{l}"], P[f"be2_{l}"])
            f = F.gelu(torch.baddbmm(P[f"bf1_{l}"], x, P[f"Wf1_{l}"]), approximate="tanh")
            h = h + torch.baddbmm(P[f"bf2_{l}"], f, P[f"Wf2_{l}"])
        last = h.view(M, N, L, d)[:, :, -1, :]
        last = self._ln(last, P["gf"], P["bef"])
        return torch.baddbmm(P["bh"], last, P["Wh"]).squeeze(-1)

    def export(self, P, m):
        return {k: v[m].detach().cpu().numpy().astype(np.float32) for k, v in P.items()}

    def n_params(self):
        P = self.init_params([0])
        return int(sum(v[0].numel() for v in P.values()))


# ===================================================================== losses
def standardise(model, mean, std, raw):
    """raw (M,N,L,3) [gap, dv, v] -> z with the third channel negated; mean/std (M,3)."""
    z = (raw - mean[:, None, None, :]) / std[:, None, None, :]
    return z * const("zc", [1.0, 1.0, -1.0], raw.device)


def rollout_per_model(model, P, seg, veh, mean, std, w, warmup, horizon, dt=DT):
    """seg (M,S,T,4) x, v, x_lead, v_lead; veh (M,S); w (M,S) segment weights summing to 1 per model. Returns (M,) loss.
    The first L-1 samples are recorded history; the rollout starts at index L-1."""
    L = model.L
    Pn = L - 1
    xt, vt, xl, vl = seg[..., 0], seg[..., 1], seg[..., 2], seg[..., 3]
    zc = const("zc", [1.0, 1.0, -1.0], seg.device)
    m_, s_ = mean[:, None, :], std[:, None, :]

    def feat(gap, dv, v):
        return torch.stack([gap, dv, v], dim=-1)                                  # (M,S,3) raw

    feats = [feat(xl[:, :, r] - xt[:, :, r], vl[:, :, r] - vt[:, :, r], vt[:, :, r]) for r in range(Pn)]
    xp, vp = xt[:, :, Pn], vt[:, :, Pn]
    gs, ss = std[:, 0:1], std[:, 2:3]
    se, ge = [], []
    for k in range(horizon):
        r = Pn + k
        feats.append(feat(xl[:, :, r] - xp, vl[:, :, r] - vp, vp))
        win = torch.stack(feats[k:k + L], dim=2) if L > 1 else feats[k][:, :, None, :]       # (M,S,L,3)
        z = ((win - m_[:, :, None, :]) / s_[:, :, None, :]) * zc
        a = model.pred(P, z, veh)
        vp = torch.clamp(vp + a * dt, min=0.0)
        xp = xp + vp * dt
        if k >= warmup:
            true_gap = xl[:, :, r + 1] - xt[:, :, r + 1]
            se.append(((vp - vt[:, :, r + 1]) / ss) ** 2)
            ge.append((((xl[:, :, r + 1] - xp) - true_gap) / gs) ** 2)
    se = torch.stack(se).mean(0)                                                  # (M,S)
    ge = torch.stack(ge).mean(0)
    return 0.5 * ((se * w).sum(1) + (ge * w).sum(1))


# ===================================================================== trainer
class Ensemble:
    """Trains M independent models on `slot_of[m]` slots of `pool`."""

    def __init__(self, pool: Pool, model, slot_of, cfg: dict, seeds, P0=None, include_init=False, log=print, graph=True,
                 val_block=None):
        self.pool, self.model, self.cfg, self.log = pool, model, dict(cfg), log
        dev = pool.dev
        self.dev = dev
        self.slot_of = torch.as_tensor(np.asarray(slot_of), dtype=torch.int64, device=dev)
        self.M = len(slot_of)
        self.seeds = list(seeds)
        P0 = P0 if P0 is not None else model.init_params(self.seeds)
        self.P = {k: v.clone().to(dev).requires_grad_(True) for k, v in P0.items()}
        self.mean, self.std = pool.mean[self.slot_of], pool.std[self.slot_of]
        self.include_init, self.use_graph = include_init, graph and dev.type == "cuda"
        self.val_block = val_block or (8192 if model.L == 1 else 256)
        L = model.L
        self.arL = torch.arange(L - 1, -1, -1, device=dev)
        self.arT = torch.arange(pool.T, device=dev)
        B, S = int(cfg["batch_size"]), int(cfg["rollout_segments"])
        self.B, self.S = B, S
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(cfg.get("sample_seed", 12345)))
        self.m = {k: torch.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.P.items()}
        self.tstep = torch.zeros((), device=dev)
        self.acc_sum = torch.zeros(self.M, device=dev)
        self.roll_sum = torch.zeros(self.M, device=dev)
        self.rows_buf = torch.zeros(self.M, B, dtype=torch.int64, device=dev)
        self.segs_buf = torch.zeros(self.M, S, dtype=torch.int64, device=dev)
        self.graph = None

    # ---- losses
    def _train_losses(self, rows, segs):
        pool, model = self.pool, self.model
        win = pool.Xtr[rows[..., None] - self.arL]                               # (M,B,L,3)
        z = ((win - self.mean[:, None, None, :]) / self.std[:, None, None, :]) * const("zc", [1.0, 1.0, -1.0], self.dev)
        veh = pool.vtr[rows]
        pred = model.pred(self.P, z, veh)
        acc = ((pred - pool.ytr[rows]) ** 2).mean(1)
        seg = pool.chunk_cat[segs[..., None] + self.arT]                         # (M,S,T,4)
        sveh = pool.chunk_row_veh[segs]
        w = torch.full((self.M, self.S), 1.0 / self.S, device=self.dev)
        roll = rollout_per_model(model, self.P, seg, sveh, self.mean, self.std, w, int(self.cfg["warmup"]), int(self.cfg["horizon"]))
        return acc, roll

    def _step(self):
        cfg = self.cfg
        aw, rw, clip, lr = float(cfg["acc_weight"]), float(cfg["rollout_weight"]), float(cfg["grad_clip"]), float(cfg["lr"])
        keys = list(self.P)
        acc, roll = self._train_losses(self.rows_buf, self.segs_buf)
        total = (aw * acc + rw * roll).sum()
        grads = torch.autograd.grad(total, [self.P[k] for k in keys])
        with torch.no_grad():
            sq = sum(g.reshape(self.M, -1).pow(2).sum(1) for g in grads)
            coef = torch.clamp(clip / (sq.sqrt() + 1e-6), max=1.0)
            self.tstep.add_(1.0)
            b1, b2, eps = 0.9, 0.999, 1e-8
            c1 = 1.0 - torch.pow(const("b1", b1, self.dev), self.tstep)
            c2 = 1.0 - torch.pow(const("b2", b2, self.dev), self.tstep)
            for k, g in zip(keys, grads):
                g = g * coef.view((-1,) + (1,) * (g.dim() - 1))
                self.m[k].mul_(b1).add_(g, alpha=1 - b1)
                self.v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (self.v[k] / c2).sqrt().add_(eps)
                self.P[k].addcdiv_(self.m[k] / c1, denom, value=-lr)
            self.acc_sum.add_(acc.detach())
            self.roll_sum.add_(roll.detach())

    def _capture(self):
        snap = ({k: v.detach().clone() for k, v in self.P.items()}, {k: v.clone() for k, v in self.m.items()},
                {k: v.clone() for k, v in self.v.items()}, self.tstep.clone())
        r0 = self.pool.valid_cat[:1].expand(self.M, self.B).contiguous()
        self.rows_buf.copy_(r0)
        self.segs_buf.copy_(self.pool.chunk_off[self.pool.chunk_start[self.slot_of]][:, None].expand(self.M, self.S))
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step()
        with torch.no_grad():
            for k in self.P:
                self.P[k].copy_(snap[0][k]); self.m[k].copy_(snap[1][k]); self.v[k].copy_(snap[2][k])
            self.tstep.copy_(snap[3])
            self.acc_sum.zero_(); self.roll_sum.zero_()
        self.graph = g

    @torch.no_grad()
    def val_losses(self):
        pool, model, M = self.pool, self.model, self.M
        vi = pool.vidx[self.slot_of]                                              # (M,maxV)
        vm = pool.vmask[self.slot_of]
        err = torch.zeros(M, device=self.dev)
        zc = const("zc", [1.0, 1.0, -1.0], self.dev)
        for a in range(0, vi.shape[1], self.val_block):
            idx = vi[:, a:a + self.val_block]
            win = pool.Xv[idx[..., None] - self.arL]
            z = ((win - self.mean[:, None, None, :]) / self.std[:, None, None, :]) * zc
            pred = model.pred(self.P, z, pool.vv[idx])
            err += (((pred - pool.yv[idx]) ** 2) * vm[:, a:a + self.val_block]).sum(1)
        acc_v = err / pool.vcount[self.slot_of]
        seg = pool.seg_v[self.slot_of]
        roll_v = rollout_per_model(model, self.P, seg, pool.seg_v_veh[self.slot_of], self.mean, self.std,
                                   pool.seg_w[self.slot_of], int(self.cfg["warmup"]), int(self.cfg["horizon"]))
        return acc_v, roll_v

    def run(self, max_models_active=None):
        cfg, M = self.cfg, self.M
        aw, rw = float(cfg["acc_weight"]), float(cfg["rollout_weight"])
        spe, max_ep, pat = int(cfg["steps_per_epoch"]), int(cfg["max_epochs"]), int(cfg["patience"])
        best_val = torch.full((M,), float("inf"), device=self.dev)
        best_P = {k: v.detach().clone() for k, v in self.P.items()}
        best_epoch = np.zeros(M, int)
        since = np.zeros(M, int)
        active = np.ones(M, bool)
        epochs_run = np.zeros(M, int)
        stopped = np.zeros(M, bool)
        hist = [[] for _ in range(M)]
        if self.include_init:
            a0, r0 = self.val_losses()
            tv = aw * a0 + rw * r0
            best_val = tv.clone()
            for m in range(M):
                hist[m].append({"epoch": 0, "train_acc": np.nan, "train_rollout": np.nan, "train_total": np.nan,
                                "val_acc": float(a0[m]), "val_rollout": float(r0[m]), "val_total": float(tv[m]), "seconds": 0.0})
        if self.use_graph:
            t0 = time.perf_counter()
            self._capture()
            self.log(f"CUDA graph captured in {time.perf_counter() - t0:.1f}s")
        t_start = time.perf_counter()
        for epoch in range(1, max_ep + 1):
            t0 = time.perf_counter()
            rows, segs = self.pool.sample_epoch(self.slot_of, spe, self.B, self.S, self.gen)
            self.acc_sum.zero_(); self.roll_sum.zero_()
            for i in range(spe):
                self.rows_buf.copy_(rows[i]); self.segs_buf.copy_(segs[i])
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self._step()
            del rows, segs
            ta, tr = (self.acc_sum / spe).cpu().numpy(), (self.roll_sum / spe).cpu().numpy()
            acc_v, roll_v = self.val_losses()
            tv = aw * acc_v + rw * roll_v
            tv_np, av_np, rv_np = tv.cpu().numpy(), acc_v.cpu().numpy(), roll_v.cpu().numpy()
            if not np.all(np.isfinite(tv_np[active])):
                self.log("WARNING non-finite validation loss in active models")
            sec = time.perf_counter() - t0
            improved = torch.zeros(M, dtype=torch.bool, device=self.dev)
            for m in range(M):
                if not active[m]:
                    continue
                hist[m].append({"epoch": epoch, "train_acc": float(ta[m]), "train_rollout": float(tr[m]),
                                "train_total": float(aw * ta[m] + rw * tr[m]), "val_acc": float(av_np[m]),
                                "val_rollout": float(rv_np[m]), "val_total": float(tv_np[m]), "seconds": sec})
                epochs_run[m] = epoch
                if tv_np[m] < float(best_val[m]):
                    improved[m] = True
                    best_val[m] = float(tv_np[m]); best_epoch[m] = epoch; since[m] = 0
                else:
                    since[m] += 1
                if since[m] >= pat:
                    active[m] = False; stopped[m] = True
            with torch.no_grad():
                for k in self.P:
                    sel = improved.view((-1,) + (1,) * (self.P[k].dim() - 1))
                    best_P[k] = torch.where(sel, self.P[k].detach(), best_P[k])
            self.log(f"epoch {epoch:03d} active={int(active.sum())}/{M} {sec:.1f}s  val_total mean(active)="
                     f"{tv_np[active].mean() if active.any() else float('nan'):.5f}  elapsed {(time.perf_counter() - t_start) / 60:.1f} min")
            if not active.any():
                break
        return {"P": best_P, "history": hist, "best_epoch": best_epoch, "best_val": best_val.cpu().numpy(),
                "epochs_run": epochs_run, "stopped_early": stopped, "wall": time.perf_counter() - t_start}


# ===================================================================== export
def write_run(d: Path, params: dict, slot: SlotData, hist: list, info: dict, meta: dict, extra_npz: dict | None = None):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "params.npz", **params, input_mean=slot.mean, input_std=slot.std, variant=np.array("unconstrained"),
             best_epoch=np.array(info["best_epoch"]), **(extra_npz or {}))
    pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
    man = {**meta, **info, "torch_version": torch.__version__, "numpy_version": np.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "dtype": "float32",
           "n_params": int(sum(v.size for v in params.values())), "train_rows": slot.train_rows, "val_rows": slot.val_rows}
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")

