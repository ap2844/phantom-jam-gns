"""Fast feature-major GRU / LSTM acceleration models (hand-written BPTT, fused gate matmuls, preallocated buffers).

Replaces the stage-3 row-major GRU for the Phase-B comparator panel.  Same parameters, init, data semantics and
objective as stage3.gru.GRUModel (see its docstring); LSTM added with PyTorch conventions:

  GRU  (gate order r,z,n):  r=s(Wir x+bir+Whr h+bhr)  z=s(...)  n=tanh(Win x+bin + r*(Whn h+bhn))  h'=(1-z)n+z h
  LSTM (gate order i,f,g,o): i,f,o=s(.)  g=tanh(.)  c'=f c+i g  h'=o tanh(c'),  gates = Wih x+bih + Whh h+bhh
  head: a = Wo h_last + bo.     Input x = standardised [gap, dv, v] with the THIRD input negated (stage1 convention).
  Params: GRU 3H^2+16H+1 (H=64: 13,313); LSTM 4(3H+H^2+2H)+H+1 (H=64: 17,729).

Speed devices (all exact reformulations):
  * feature-major layout: states are (H, n); gate blocks are contiguous row slices; one (G*H x H)@(H x n) matmul per step
    (recurrent part; the K=3 input part is a single batched matmul over all time steps for recorded windows),
  * sigmoid via 0.5*tanh(0.5 s)+0.5 with the 0.5 folded into the weights of the sigmoid gate rows (one tanh over all
    gate rows), preallocated per-(T,n) workspaces, np.<ufunc>(out=...) everywhere,
  * weight gradients are NOT accumulated per step: per-step pre-activation gradients are stored and the weight/bias
    gradients are formed by one large matmul over (time x batch) at the end,
  * the acc loss is processed in blocks of `block` windows (cache-sized buffers).
Training semantics (persistent state): hidden state warm-started over the L-1 recorded prehistory samples (BPTT
through the warm-up), rollout continues with simulated states; acc loss on teacher-forced L-windows from zero state
(which is exactly the cf-stability window used for the one-step loss).  rnn_mode="window_reset" (cf-stability's
forward re-runs the whole L-window from a zero state at EVERY simulation step) is implemented for replay only.
"""
from __future__ import annotations

import numpy as np

from phantomjam.stage2 import data as D2

GKEYS = ("Wih", "Whh", "bih", "bhh", "Wo", "bo")
RNN_MODES = ("persistent", "window_reset")


def gru_n_params(H: int) -> int:
    return 3 * H * H + 16 * H + 1


def lstm_n_params(H: int) -> int:
    return 4 * (3 * H + H * H + 2 * H) + H + 1


def rnn_shapes(cell: str, H: int) -> dict:
    G = 3 if cell == "gru" else 4
    return {"Wih": (G * H, 3), "Whh": (G * H, H), "bih": (G * H,), "bhh": (G * H,), "Wo": (1, H), "bo": (1,)}


# =================================================================================================== workspaces
class WS:
    pass


def _make_ws(eng, T: int, n: int, dtype) -> WS:
    ws = WS()
    H, GH = eng.H, eng.G * eng.H
    ws.T, ws.n = T, n
    ws.HS = np.zeros((H, T + 1, n), dtype)
    ws.X = np.empty((3, T, n), dtype)
    ws.GI = np.empty((GH, T, n), dtype)
    ws.gi1 = np.empty((GH, n), dtype)
    ws.gh = np.empty((GH, n), dtype)
    ws.t1 = np.empty((H, n), dtype)
    ws.t2 = np.empty((H, n), dtype)
    ws.dhp = np.empty((H, n), dtype)
    eng.alloc(ws, T, n, dtype)
    return ws


# =================================================================================================== GRU engine
class GRUEngine:
    G = 3

    def __init__(self, H):
        self.H = H

    def alloc(self, ws, T, n, dtype):
        H = self.H
        ws.RZ = np.empty((2 * H, T, n), dtype)
        ws.NN = np.empty((H, T, n), dtype)
        ws.GHN = np.empty((H, T, n), dtype)
        ws.DGH = np.empty((3 * H, T, n), dtype)        # [dr_pre; dz_pre; dn_pre * r]   (grad wrt gh)
        ws.DN = np.empty((H, T, n), dtype)             # dn_pre                          (grad wrt gi, n rows)

    def effective(self, p, dtype):
        H = self.H
        e = {"Wih": p["Wih"], "Whh": p["Whh"], "bih": p["bih"], "bhh": p["bhh"]}
        half = np.ones((3 * H, 1), dtype)
        half[:2 * H] = 0.5                              # sigmoid rows pre-scaled by 1/2 (tanh trick)
        e["Wih_s"] = np.ascontiguousarray(p["Wih"] * half)
        e["Whh_s"] = np.ascontiguousarray(p["Whh"] * half)
        e["bih_s"] = np.ascontiguousarray((p["bih"][:, None] * half))
        e["bhh_s"] = np.ascontiguousarray((p["bhh"][:, None] * half))
        e["WhhT"] = np.ascontiguousarray(p["Whh"].T)
        e["WihT"] = np.ascontiguousarray(p["Wih"].T)
        e["b_gi"] = e["bih_s"]
        return e

    def gi_all(self, ws, e, t0, t1):
        """gate input pre-activations (incl. bias) for steps t0..t1-1 from ws.X (one batched matmul)."""
        n, k = ws.n, t1 - t0
        gi = ws.GI[:, t0:t1, :]
        np.matmul(e["Wih_s"], ws.X[:, t0:t1, :].reshape(3, k * n), out=gi.reshape(-1, k * n))
        gi += e["b_gi"][:, :, None]
    def gi_step(self, ws, e, t):
        gi = ws.GI[:, t, :]
        np.matmul(e["Wih_s"], ws.X[:, t, :], out=gi)
        gi += e["b_gi"]
        return gi

    def fwd(self, ws, e, t):
        H = self.H
        gi = ws.GI[:, t, :]
        h = ws.HS[:, t, :]
        gh = ws.gh
        np.matmul(e["Whh_s"], h, out=gh)
        gh += e["bhh_s"]
        rz = ws.RZ[:, t, :]
        np.add(gi[:2 * H], gh[:2 * H], out=rz)
        np.tanh(rz, out=rz)
        rz *= 0.5
        rz += 0.5
        ghn = ws.GHN[:, t, :]
        ghn[...] = gh[2 * H:]
        nn = ws.NN[:, t, :]
        np.multiply(rz[:H], ghn, out=nn)
        nn += gi[2 * H:]
        np.tanh(nn, out=nn)
        hn = ws.HS[:, t + 1, :]
        np.subtract(h, nn, out=hn)
        hn *= rz[H:]
        hn += nn

    def bwd_begin(self, ws):
        pass

    def bwd(self, ws, e, t, dh):
        H = self.H
        h = ws.HS[:, t, :]
        r, z = ws.RZ[:H, t, :], ws.RZ[H:, t, :]
        nn, ghn = ws.NN[:, t, :], ws.GHN[:, t, :]
        t1, t2 = ws.t1, ws.t2
        dgh = ws.DGH[:, t, :]
        dr, dz, dnr = dgh[:H], dgh[H:2 * H], dgh[2 * H:]
        dn = ws.DN[:, t, :]
        np.multiply(nn, nn, out=t1)
        np.subtract(1.0, t1, out=t1)
        np.subtract(1.0, z, out=t2)
        t2 *= dh
        np.multiply(t1, t2, out=dn)                     # dn_pre = dh (1-z)(1-n^2)
        np.subtract(h, nn, out=t1)
        t1 *= dh
        t1 *= z
        np.subtract(1.0, z, out=t2)
        np.multiply(t1, t2, out=dz)                     # dz_pre = dh (h-n) z (1-z)
        np.multiply(dn, ghn, out=t1)
        t1 *= r
        np.subtract(1.0, r, out=t2)
        np.multiply(t1, t2, out=dr)                     # dr_pre = dn ghn r (1-r)
        np.multiply(dn, r, out=dnr)
        dhp = ws.dhp
        np.multiply(dh, z, out=t1)
        np.matmul(e["WhhT"], dgh, out=dhp)
        dhp += t1
        return dhp

    def dx(self, ws, e, t):
        H = self.H
        dgh = ws.DGH[:, t, :]
        out = e["WihT"][:, :2 * H] @ dgh[:2 * H]
        out += e["WihT"][:, 2 * H:] @ ws.DN[:, t, :]
        return out

    def finish(self, ws, e, T, g):
        H, n = self.H, ws.n
        DGH = ws.DGH[:, :T, :].reshape(3 * H, T * n)
        DN = ws.DN[:, :T, :].reshape(H, T * n)
        Hs = ws.HS[:, :T, :].reshape(H, T * n)
        X = ws.X[:, :T, :].reshape(3, T * n)
        g["Whh"] += DGH @ Hs.T
        g["Wih"][:2 * H] += DGH[:2 * H] @ X.T
        g["Wih"][2 * H:] += DN @ X.T
        g["bih"][:2 * H] += DGH[:2 * H].sum(1)
        g["bih"][2 * H:] += DN.sum(1)
        g["bhh"] += DGH.sum(1)

    def hist_out(self, ws, T):
        return ws.HS[:, T, :]

    # ---- row-major numpy cell for replay (n, H)
    @staticmethod
    def cell_rm(p, x, state):
        H = state.shape[1]
        gi = x @ p["Wih"].T + p["bih"]
        gh = state @ p["Whh"].T + p["bhh"]
        r = 0.5 * (1.0 + np.tanh(0.5 * (gi[:, :H] + gh[:, :H])))
        z = 0.5 * (1.0 + np.tanh(0.5 * (gi[:, H:2 * H] + gh[:, H:2 * H])))
        nn = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h2 = (1 - z) * nn + z * state
        return h2, h2

    @staticmethod
    def zero_rm(n, H, dtype):
        return np.zeros((n, H), dtype)

    @staticmethod
    def out_rm(state, H):
        return state


# =================================================================================================== LSTM engine
class LSTMEngine:
    """Internal gate order (i, f, o, g) so the three sigmoid blocks are contiguous; params keep PyTorch (i, f, g, o)."""
    G = 4

    def __init__(self, H):
        self.H = H
        idx = np.arange(4 * H).reshape(4, H)
        self.perm = idx[[0, 1, 3, 2]].reshape(-1)       # internal row j <- original row perm[j]

    def alloc(self, ws, T, n, dtype):
        H = self.H
        ws.A = np.empty((4 * H, T, n), dtype)           # activated gates i,f,o (sigmoid) and g (tanh)
        ws.C = np.zeros((H, T + 1, n), dtype)
        ws.TC = np.empty((H, T, n), dtype)
        ws.D = np.empty((4 * H, T, n), dtype)
        ws.dc = np.empty((H, n), dtype)
        ws.dc2 = np.empty((H, n), dtype)
        ws.t3 = np.empty((H, n), dtype)

    def effective(self, p, dtype):
        H, pm = self.H, self.perm
        Wih, Whh = p["Wih"][pm], p["Whh"][pm]
        b = (p["bih"] + p["bhh"])[pm]
        half = np.ones((4 * H, 1), dtype)
        half[:3 * H] = 0.5
        return {"Wih": np.ascontiguousarray(Wih), "Whh": np.ascontiguousarray(Whh),
                "Wih_s": np.ascontiguousarray(Wih * half), "Whh_s": np.ascontiguousarray(Whh * half),
                "b_gi": np.ascontiguousarray(b[:, None] * half),
                "WhhT": np.ascontiguousarray(Whh.T), "WihT": np.ascontiguousarray(Wih.T)}

    gi_all = GRUEngine.gi_all
    gi_step = GRUEngine.gi_step

    def fwd(self, ws, e, t):
        H = self.H
        h = ws.HS[:, t, :]
        gh = ws.gh
        np.matmul(e["Whh_s"], h, out=gh)
        A = ws.A[:, t, :]
        np.add(ws.GI[:, t, :], gh, out=A)
        np.tanh(A, out=A)
        s = A[:3 * H]
        s *= 0.5
        s += 0.5
        i, f, o, g = A[:H], A[H:2 * H], A[2 * H:3 * H], A[3 * H:]
        c1 = ws.C[:, t + 1, :]
        np.multiply(f, ws.C[:, t, :], out=c1)
        np.multiply(i, g, out=ws.t1)
        c1 += ws.t1
        tc = ws.TC[:, t, :]
        np.tanh(c1, out=tc)
        np.multiply(o, tc, out=ws.HS[:, t + 1, :])

    def bwd_begin(self, ws):
        ws.dc[...] = 0

    def bwd(self, ws, e, t, dh):
        H = self.H
        A = ws.A[:, t, :]
        i, f, o, g = A[:H], A[H:2 * H], A[2 * H:3 * H], A[3 * H:]
        tc = ws.TC[:, t, :]
        t1, t2, dc = ws.t1, ws.t2, ws.dc
        D = ws.D[:, t, :]
        di, df, do, dg = D[:H], D[H:2 * H], D[2 * H:3 * H], D[3 * H:]
        # dc += dh * o * (1 - tc^2)
        np.multiply(tc, tc, out=t1)
        np.subtract(1.0, t1, out=t1)
        t1 *= o
        t1 *= dh
        dc += t1
        # do_pre = dh * tc * o (1-o)
        np.subtract(1.0, o, out=t2)
        t2 *= o
        t2 *= tc
        np.multiply(t2, dh, out=do)
        # di_pre = dc * g * i (1-i)
        np.subtract(1.0, i, out=t2)
        t2 *= i
        t2 *= g
        np.multiply(t2, dc, out=di)
        # df_pre = dc * c_prev * f (1-f)
        np.subtract(1.0, f, out=t2)
        t2 *= f
        t2 *= ws.C[:, t, :]
        np.multiply(t2, dc, out=df)
        # dg_pre = dc * i (1-g^2)
        np.multiply(g, g, out=t2)
        np.subtract(1.0, t2, out=t2)
        t2 *= i
        np.multiply(t2, dc, out=dg)
        dc *= f                                          # dc_prev
        dhp = ws.dhp
        np.matmul(e["WhhT"], D, out=dhp)
        return dhp

    def dx(self, ws, e, t):
        return e["WihT"] @ ws.D[:, t, :]

    def finish(self, ws, e, T, g):
        H, n = self.H, ws.n
        D = ws.D[:, :T, :].reshape(4 * H, T * n)
        Hs = ws.HS[:, :T, :].reshape(H, T * n)
        X = ws.X[:, :T, :].reshape(3, T * n)
        g["Whh"] += D @ Hs.T
        g["Wih"] += D @ X.T
        g["b"] += D.sum(1)

    def hist_out(self, ws, T):
        return ws.HS[:, T, :]

    @staticmethod
    def cell_rm(p, x, state):
        H = state.shape[1] // 2
        h, c = state[:, :H], state[:, H:]
        gates = x @ p["Wih"].T + h @ p["Whh"].T + (p["bih"] + p["bhh"])
        sg = lambda v: 0.5 * (1.0 + np.tanh(0.5 * v))
        i, f, g, o = sg(gates[:, :H]), sg(gates[:, H:2 * H]), np.tanh(gates[:, 2 * H:3 * H]), sg(gates[:, 3 * H:])
        c2 = f * c + i * g
        h2 = o * np.tanh(c2)
        return h2, np.concatenate([h2, c2], axis=1)

    @staticmethod
    def zero_rm(n, H, dtype):
        return np.zeros((n, 2 * H), dtype)


# =================================================================================================== model
class FastRNNModel:
    variant = "unconstrained"

    def __init__(self, cell, mean, std, dtype=np.float32, L=30, hidden=64, gap_barrier_weight=0.0,
                 gap_barrier_smin=2.0, rnn_mode="persistent", block=512, **_):
        if cell not in ("gru", "lstm"):
            raise ValueError("cell must be gru or lstm")
        if rnn_mode not in RNN_MODES:
            raise ValueError(f"rnn_mode must be one of {RNN_MODES}")
        self.kind, self.cell = cell, cell
        self.dtype, self.L, self.hidden = np.dtype(dtype), int(L), int(hidden)
        if self.L < 1 or self.hidden < 1:
            raise ValueError("L and hidden must be >= 1")
        self.mean = np.asarray(mean, dtype=self.dtype).reshape(3)
        self.std = np.asarray(std, dtype=self.dtype).reshape(3)
        if not np.all(self.std > 0):
            raise ValueError("non-positive input std")
        self.rnn_mode, self.block = rnn_mode, int(block)
        self.shapes = rnn_shapes(cell, self.hidden)
        self.eng = GRUEngine(self.hidden) if cell == "gru" else LSTMEngine(self.hidden)
        self.prehist = self.min_run = self.L - 1
        self.gap_barrier_weight, self.gap_barrier_smin = float(gap_barrier_weight), float(gap_barrier_smin)
        if self.gap_barrier_weight != 0.0:
            raise NotImplementedError("gap barrier not implemented in stage5 rnn models")
        self.last_terms = None
        self._ws = {}

    # ---- parameters
    def n_params(self) -> int:
        return int(sum(int(np.prod(s)) for s in self.shapes.values()))

    def init_params(self, seed):
        tag = 0x6A17 if self.cell == "gru" else 0x15A7
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), tag]))
        bound = 1.0 / np.sqrt(self.hidden)
        return {k: np.ascontiguousarray((2 * rng.random(self.shapes[k]) - 1) * bound, dtype=self.dtype) for k in GKEYS}

    def effective(self, params):
        e = self.eng.effective(params, self.dtype)
        e["wo"] = np.ascontiguousarray(params["Wo"][0])
        e["bo"] = params["bo"]
        return e

    def zeros_like_params(self):
        z = {k: np.zeros(self.shapes[k], dtype=self.dtype) for k in GKEYS}
        if self.cell == "lstm":
            z["b"] = np.zeros(4 * self.hidden, dtype=self.dtype)       # internal combined bias grad
        return z

    def param_grads(self, params, geff):
        if self.cell == "gru":
            return {k: geff[k] for k in GKEYS}
        pm = self.eng.perm
        out = {"Wo": geff["Wo"], "bo": geff["bo"]}
        for k, src in (("Wih", "Wih"), ("Whh", "Whh")):
            gg = np.empty_like(geff[src])
            gg[pm] = geff[src]
            out[k] = gg
        gb = np.empty_like(geff["b"])
        gb[pm] = geff["b"]
        out["bih"], out["bhh"] = gb, gb.copy()
        return out

    # ---- inputs / workspaces
    def transform(self, x):
        z = (np.asarray(x, dtype=self.dtype) - self.mean) / self.std
        z[..., 2] *= -1
        return z

    def ws(self, T, n):
        key = (T, n)
        if key not in self._ws:
            if len(self._ws) >= 4:
                self._ws.pop(next(iter(self._ws)))
            self._ws[key] = _make_ws(self.eng, T, n, self.dtype)
        return self._ws[key]

    # ---- one-step acc loss on windows
    def draw_idx(self, prep, rng, bs):
        valid = prep.valid_idx("train", self.min_run)
        return valid[rng.integers(0, len(valid), size=bs)]

    def acc_batch(self, prep, split, idx):
        return D2.gather_windows(prep.X[split], idx, self.L), prep.y[split][idx]

    def _block_fwd(self, e, win):
        n, L = win.shape[0], win.shape[1]
        ws = self.ws(L, n)
        Z = self.transform(win)                                          # (n, L, 3)
        ws.X[...] = Z.transpose(2, 1, 0)
        ws.HS[:, 0, :] = 0
        if self.cell == "lstm":
            ws.C[:, 0, :] = 0
        eng = self.eng
        eng.gi_all(ws, e, 0, L)
        for t in range(L):
            eng.fwd(ws, e, t)
        h = eng.hist_out(ws, L)
        a = np.dot(e["wo"], h) + e["bo"][0]
        return ws, h, a

    def predict(self, eff, batch):
        win = batch[0]
        out = np.empty(win.shape[0], self.dtype)
        B = self.block
        for s in range(0, win.shape[0], B):
            out[s:s + B] = self._block_fwd(eff, win[s:s + B])[2]
        return out

    def acc_loss(self, eff, batch, geff=None, scale=1.0):
        win, y = batch
        N, B = win.shape[0], self.block
        tot = 0.0
        eng = self.eng
        for s in range(0, N, B):
            ws, h, a = self._block_fwd(eff, win[s:s + B])
            diff = a - y[s:s + B]
            tot += float(np.sum(diff * diff, dtype=np.float64))
            if geff is None:
                continue
            da = diff * self.dtype.type(2.0 * scale / N)
            geff["Wo"] += (h @ da)[None, :]
            geff["bo"] += da.sum()
            dh = eff["wo"][:, None] * da[None, :]
            L = win.shape[1]
            eng.bwd_begin(ws)
            for t in range(L - 1, -1, -1):
                dh = eng.bwd(ws, eff, t, dh)
            eng.finish(ws, eff, L, geff)
        return tot / N

    # ---- rollout (persistent state; recorded prehistory warm start)
    def rollout_loss(self, eff, seg, dt=0.1, horizon=80, warmup=30, geff=None, scale=1.0):
        if self.rnn_mode != "persistent":
            raise NotImplementedError("rnn_mode='window_reset' training is not implemented (replay/timing only)")
        dtype, P, eng = self.dtype, self.prehist, self.eng
        T = P + horizon + 1
        if seg.shape[1] < T:
            raise ValueError("segments shorter than (L-1)+horizon+1")
        XT, VT, XL, VL = (np.ascontiguousarray(seg[i, :T], dtype=dtype) for i in range(4))
        n = XT.shape[1]
        Tt = P + horizon
        ws = self.ws(Tt, n)
        dtf, zero = dtype.type(dt), dtype.type(0)
        gs, ss = dtype.type(float(self.std[0])), dtype.type(float(self.std[2]))
        TG = XL - XT
        m0, m1, m2 = self.mean
        s0, s1, s2 = self.std
        wo, bo = eff["wo"], eff["bo"][0]
        grad = geff is not None
        nsc = horizon - warmup
        X = ws.X
        ws.HS[:, 0, :] = 0
        if self.cell == "lstm":
            ws.C[:, 0, :] = 0
        if P:
            X[0, :P] = ((XL[:P] - XT[:P]) - m0) / s0
            X[1, :P] = ((VL[:P] - VT[:P]) - m1) / s1
            X[2, :P] = -((VT[:P] - m2) / s2)
            eng.gi_all(ws, eff, 0, P)
        for r in range(P):
            eng.fwd(ws, eff, r)
        MASK = np.empty((horizon, n), dtype)
        EV = np.empty((max(nsc, 0), n), dtype)
        EG = np.empty((max(nsc, 0), n), dtype)
        x, v = XT[P].copy(), VT[P].copy()
        for k in range(horizon):
            r = P + k
            xr = X[:, r, :]
            np.subtract(XL[r], x, out=xr[0])
            xr[0] -= m0
            xr[0] /= s0
            np.subtract(VL[r], v, out=xr[1])
            xr[1] -= m1
            xr[1] /= s1
            np.subtract(v, m2, out=xr[2])
            xr[2] /= -s2
            eng.gi_step(ws, eff, r)
            eng.fwd(ws, eff, r)
            a = np.dot(wo, ws.HS[:, r + 1, :]) + bo
            pre = v + dtf * a
            MASK[k] = pre >= zero
            v = np.maximum(pre, zero)
            x = x + dtf * v
            if k >= warmup:
                EV[k - warmup] = (v - VT[r + 1]) / ss
                EG[k - warmup] = ((XL[r + 1] - x) - TG[r + 1]) / gs
        roll = float(dtype.type(0.5) * (np.mean(EV * EV) + np.mean(EG * EG)))
        self.last_terms = (roll, 0.0)
        if not grad:
            return roll
        N = dtype.type(nsc * n)
        cv = dtype.type(scale) / (ss * N)
        cx = -dtype.type(scale) / (gs * N)
        carry_x = np.zeros(n, dtype)
        carry_v = np.zeros(n, dtype)
        carry_h = np.zeros((self.hidden, n), dtype)
        DA = np.zeros((horizon, n), dtype)
        eng.bwd_begin(ws)
        dh = np.empty((self.hidden, n), dtype)
        for k in range(horizon - 1, -1, -1):
            gx, gv = carry_x, carry_v
            if k >= warmup:
                gx = gx + cx * EG[k - warmup]
                gv = gv + cv * EV[k - warmup]
            gv = gv + dtf * gx
            gu = gv * MASK[k]
            da = dtf * gu
            DA[k] = da
            np.multiply(wo[:, None], da[None, :], out=dh)
            dh += carry_h
            carry_h = eng.bwd(ws, eff, P + k, dh)
            dz = eng.dx(ws, eff, P + k)
            carry_x = gx - dz[0] / s0
            carry_v = gu - dz[1] / s1 - dz[2] / s2
        for r in range(P - 1, -1, -1):
            carry_h = eng.bwd(ws, eff, r, carry_h)
        Hs = ws.HS[:, P + 1:Tt + 1, :].reshape(self.hidden, horizon * n)
        geff["Wo"] += (Hs @ DA.reshape(-1))[None, :]
        geff["bo"] += DA.sum()
        eng.finish(ws, eff, Tt, geff)
        return roll

    def bound(self, params):
        return BoundRNN(self, params)

    def meta(self):
        return {"model": self.cell, "variant": "unconstrained", "history_len": self.L, "hidden": self.hidden,
                "n_params": self.n_params(), "rnn_mode": self.rnn_mode, "implementation": "stage5.rnn (fast)"}


# =================================================================================================== replay component
class BoundRNN:
    """Stateful replay component. persistent: state = (h) / (h|c); window_reset: state = raw prehistory buffer
    (n, L-1, 3); every step re-runs the L-window (buffer + current sample) from a zero state (cf-stability forward)."""

    def __init__(self, model: FastRNNModel, params: dict, mode: str | None = None):
        self.model, self.p = model, {k: np.asarray(v, dtype=model.dtype) for k, v in params.items()}
        self.mode = mode or model.rnn_mode
        self.dtype, self.hist_len = model.dtype, model.L - 1
        self.cell = GRUEngine if model.cell == "gru" else LSTMEngine
        self.wo = np.ascontiguousarray(self.p["Wo"][0])
        self.bo = self.p["bo"][0]

    def _run(self, Z, state):
        for t in range(Z.shape[1]):
            h, state = self.cell.cell_rm(self.p, np.ascontiguousarray(Z[:, t]), state)
        return h, state

    def init_state(self, pre):
        hist = np.asarray(pre["hist"])
        P = self.model.L - 1
        if hist.shape[1] < P:
            raise ValueError("prehistory shorter than L-1")
        hist = hist[:, hist.shape[1] - P:, :].astype(self.dtype)
        if self.mode == "window_reset":
            return np.ascontiguousarray(hist)
        st = self.cell.zero_rm(hist.shape[0], self.model.hidden, self.dtype)
        if P:
            _, st = self._run(self.model.transform(hist), st)
        return st

    def step(self, state, x, c=None):
        x = np.asarray(x, dtype=self.dtype)
        if self.mode == "persistent":
            h, st = self.cell.cell_rm(self.p, self.model.transform(x), state)
            a = (h @ self.wo + self.bo).astype(self.dtype)
            return a, st.astype(self.dtype, copy=False)
        win = np.concatenate([state, x[:, None, :]], axis=1)
        h, _ = self._run(self.model.transform(win), self.cell.zero_rm(win.shape[0], self.model.hidden, self.dtype))
        a = (h @ self.wo + self.bo).astype(self.dtype)
        return a, np.ascontiguousarray(win[:, 1:])
