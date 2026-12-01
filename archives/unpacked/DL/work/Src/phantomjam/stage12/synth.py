"""E2: synthetic known-answer noise experiment (linear laws with known margin; plain / corrected / sham / partial arms).

a = f_s (s - s0) + f_dv dv + f_v v,  dv = v_leader - v, dt = 0.1, semi-implicit Euler (v' = max(v + dt a, 0); x' += dt v').
Noise arms are exactly stage10.train.noise_batch (v~ = v + d, dv~ = dv - d; corrected target a - d/dt; sham a - d'/dt; partial a - alpha d/dt).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage10.margins import equilibrium
from phantomjam.stage10.train import noise_batch

DT = 0.1
S0 = 5.0
F_DV, F_V = 0.6, -0.3
REGIMES = {"stable": 0.12, "near": -0.005, "unstable": -0.04}     # target margins
ARMS = ("clean", "plain", "corrected", "sham", "partial")
ETAS = (0.01, 0.05)
ALPHA = 0.5


def margin(fs, fdv, fv):
    return 0.5 * fv * fv - fdv * fv - fs


def law_from_margin(m: float, f_dv: float = F_DV, f_v: float = F_V, s0: float = S0) -> dict:
    fs = 0.5 * f_v ** 2 + f_dv * abs(f_v) - m
    if fs <= 0:
        raise ValueError("margin too large for these gains")
    return {"f_s": fs, "f_dv": f_dv, "f_v": f_v, "s0": s0, "margin": margin(fs, f_dv, f_v)}


def law_fn(law: dict):
    def f(x):
        x = np.asarray(x, float)
        return law["f_s"] * (x[:, 0] - law["s0"]) + law["f_dv"] * x[:, 1] + law["f_v"] * x[:, 2]
    return f


def eq_gap(law: dict, v: float) -> float:
    return law["s0"] + abs(law["f_v"]) / law["f_s"] * v


# ------------------------------------------------------------------ simulation
def leader_speeds(n_runs: int, n_steps: int, rng) -> np.ndarray:
    t = np.arange(n_steps) * DT
    base = rng.uniform(10, 20, size=(n_runs, 1))
    v = np.repeat(base, n_steps, axis=1)
    for _ in range(4):
        amp = rng.uniform(0.5, 1.8, size=(n_runs, 1))
        per = rng.uniform(5, 40, size=(n_runs, 1))
        ph = rng.uniform(0, 2 * np.pi, size=(n_runs, 1))
        v += amp * np.sin(2 * np.pi * t[None] / per + ph)
    ou = np.zeros((n_runs, n_steps))
    e = rng.standard_normal((n_runs, n_steps))
    for k in range(1, n_steps):
        ou[:, k] = 0.98 * ou[:, k - 1] + 0.08 * e[:, k]
    return np.maximum(v + ou, 2.0)


def simulate(law_f, law: dict, n_runs: int, T: float, rng, a_noise: float = 0.05):
    """Follower behind simulated leaders. Returns X (n,3)=[s, dv, v] and a (n,) (the acceleration that was applied)."""
    n = int(round(T / DT))
    vl = leader_speeds(n_runs, n, rng)
    v = vl[:, 0].copy()
    s = np.array([eq_gap(law, x) for x in v])
    S, DV, V, A = (np.empty((n, n_runs)) for _ in range(4))
    for k in range(n):
        dv = vl[:, k] - v
        a = law_f(np.stack([s, dv, v], 1)) + a_noise * rng.standard_normal(n_runs)
        S[k], DV[k], V[k], A[k] = s, dv, v, a
        v_new = np.maximum(v + DT * a, 0.0)
        s = s + DT * ((vl[:, k + 1] if k + 1 < n else vl[:, k]) - v_new)
        v = v_new
    ok = (S.min(0) > 0.5)                                      # drop crashed runs
    X = np.stack([S[:, ok].ravel(), DV[:, ok].ravel(), V[:, ok].ravel()], 1)
    return X, A[:, ok].ravel(), int(ok.sum())


# ------------------------------------------------------------------ arms and fits
def make_arm(X, a, arm: str, eta: float, sd_v: float, rep: int, alpha: float = ALPHA):
    """(X~, y~, delta) with the stage-10 convention; delta recovered from the v column. Same rep+eta -> same delta in every arm."""
    nrng = np.random.default_rng(np.random.SeedSequence([int(rep), int(round(eta * 1e4)), 0xE2]))
    Xn, y = noise_batch(arm, X.astype(np.float64), a.astype(np.float64), sd_v, eta, alpha, nrng)
    return Xn, y, Xn[:, 2] - X[:, 2]


def fit_linear(X, y) -> dict:
    A = np.c_[X, np.ones(len(X))]
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    return {"f_s": w[0], "f_dv": w[1], "f_v": w[2], "c": w[3]}


def analytic_shift(Xn, delta, dt: float = DT, alpha: float = 1.0) -> np.ndarray:
    """Predicted w_corr - w_plain = -(alpha/dt) Cov(x~)^-1 Cov(x~, delta) on [s, dv, v] (sample moments, intercept absorbed by centring)."""
    Xc = Xn - Xn.mean(0)
    dc = delta - delta.mean()
    C = Xc.T @ Xc / len(Xn)
    cd = Xc.T @ dc / len(Xn)
    return -(alpha / dt) * np.linalg.solve(C, cd)


# ------------------------------------------------------------------ tanh MLP 3-32-32-1
class MLP:
    def __init__(self, mean, std, seed: int, h: int = 32):
        r = np.random.default_rng(np.random.SeedSequence([int(seed), 0xA11]))
        self.mean, self.std = np.asarray(mean, float), np.asarray(std, float)
        u = lambda a, b, fan: (2 * r.random((a, b)) - 1) / np.sqrt(fan)    # noqa: E731
        self.p = {"W1": u(3, h, 3), "b1": u(1, h, 3)[0], "W2": u(h, h, h), "b2": u(1, h, h)[0], "w3": u(h, 1, h)[:, 0], "b3": np.zeros(1)}

    def fwd(self, x):
        z = (np.asarray(x, float) - self.mean) / self.std
        h1 = np.tanh(z @ self.p["W1"] + self.p["b1"])
        h2 = np.tanh(h1 @ self.p["W2"] + self.p["b2"])
        return h2 @ self.p["w3"] + self.p["b3"][0], z, h1, h2

    def __call__(self, x):
        return self.fwd(x)[0]

    def jac(self, x):
        _, z, h1, h2 = self.fwd(x)
        g2 = self.p["w3"][None] * (1 - h2 ** 2)
        g1 = (g2 @ self.p["W2"].T) * (1 - h1 ** 2)
        return (g1 @ self.p["W1"].T) / self.std

    def train(self, X, y, steps: int = 4000, batch: int = 1024, lr: float = 3e-3, seed: int = 0, val_frac: float = 0.1):
        r = np.random.default_rng(seed)
        n = len(X)
        perm = r.permutation(n)
        nv = int(n * val_frac)
        iv, it = perm[:nv], perm[nv:]
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        s = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, bp = np.inf, None
        for t in range(1, steps + 1):
            idx = it[r.integers(0, len(it), batch)]
            a, z, h1, h2 = self.fwd(X[idx])
            da = 2 * (a - y[idx]) / batch
            g = {"b3": np.array([da.sum()]), "w3": h2.T @ da}
            d2 = da[:, None] * self.p["w3"][None] * (1 - h2 ** 2)
            g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
            d1 = (d2 @ self.p["W2"].T) * (1 - h1 ** 2)
            g["W1"], g["b1"] = z.T @ d1, d1.sum(0)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                self.p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
            if t % max(1, steps // 20) == 0:
                v = float(np.mean((self(X[iv]) - y[iv]) ** 2))
                if v < best:
                    best, bp = v, {k: x.copy() for k, x in self.p.items()}
        if bp is not None:
            self.p = bp
        return best


def mlp_margin(net: MLP, X) -> dict:
    """Margin from the Jacobian at the equilibria (a(s*,0,v)=0) found at the 25/50/75 % speed quantiles of the support."""
    rows = []
    for q in (25, 50, 75):
        v0 = float(np.percentile(X[:, 2], q))
        near = np.abs(X[:, 2] - v0) < 1.5
        if near.sum() < 50:
            continue
        lo, hi = np.percentile(X[near, 0], [5, 95])
        s = equilibrium(net, v0, float(lo), float(hi))
        if s is None:
            continue
        J = net.jac(np.array([[s, 0.0, v0]]))[0]
        rows.append((J[0], J[1], J[2]))
    if not rows:
        return {"f_s": np.nan, "f_dv": np.nan, "f_v": np.nan, "n_eq": 0}
    fs, fdv, fv = np.mean(rows, 0)
    return {"f_s": fs, "f_dv": fdv, "f_v": fv, "n_eq": len(rows)}


# ------------------------------------------------------------------ amplification
def amplification(fn, v0: float, gap0: float | None, n_follow: int = 4, depth: float = 2.0, T: float = 80.0) -> float:
    """Dip-depth ratio last follower / leader for a platoon of identical followers (nan if no equilibrium or a collision)."""
    if gap0 is None or not np.isfinite(gap0):
        return float("nan")
    n = int(T / DT)
    t = np.arange(n + 1) * DT
    vl = v0 - depth * np.where(t < 10, np.sin(np.pi * t / 10) ** 2, 0.0)
    v = np.full(n_follow, v0)
    s = np.full(n_follow, gap0)
    vmin = v.copy()
    lead_prev = vl[0]
    for k in range(n):
        lead_v = np.concatenate([[vl[k]], v[:-1]])
        a = np.asarray(fn(np.stack([s, lead_v - v, v], 1)), float)
        vn = np.maximum(v + DT * a, 0.0)
        lead_next = np.concatenate([[vl[k + 1]], vn[:-1]])
        s = s + DT * (lead_next - vn)
        v = vn
        vmin = np.minimum(vmin, v)
        if (s <= 0).any() or not np.isfinite(v).all():
            return float("nan")
    return float((v0 - vmin[-1]) / depth)


# ------------------------------------------------------------------ experiment
def lin_fn(c: dict):
    return lambda x: c["f_s"] * np.asarray(x)[:, 0] + c["f_dv"] * np.asarray(x)[:, 1] + c["f_v"] * np.asarray(x)[:, 2] + c["c"]


def run_e2(out: Path, n_rep: int = 20, n_runs: int = 40, T: float = 300.0, mlp_seeds: int = 5, mlp_steps: int = 4000,
           regimes=None, log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    regimes = regimes or REGIMES
    lin_rows, mlp_rows, ana_rows = [], [], []
    t0 = time.time()
    for rname, m in regimes.items():
        law = law_from_margin(m)
        f_true = law_fn(law)
        amp_true = amplification(f_true, 15.0, eq_gap(law, 15.0))
        for rep in range(max(n_rep, mlp_seeds)):
            rng = np.random.default_rng(np.random.SeedSequence([rep, 0x5EED, int(round(m * 1e4)) + 10 ** 6]))
            X, a, nrun = simulate(f_true, law, n_runs, T, rng)
            sd_v = float(X[:, 2].std())
            for eta in (0.0,) + ETAS:
                for arm in ARMS:
                    if (arm == "clean") != (eta == 0.0):
                        continue
                    Xn, y, delta = ((X, a, np.zeros(len(X))) if arm == "clean" else make_arm(X, a, arm, eta, sd_v, rep))
                    base = {"regime": rname, "eta": eta, "arm": arm, "rep": rep, "m_true": law["margin"], "amp_true": amp_true,
                            "f_s_true": law["f_s"], "f_dv_true": law["f_dv"], "f_v_true": law["f_v"], "n": len(X), "runs_kept": nrun}
                    if rep < n_rep:
                        c = fit_linear(Xn, y)
                        mh = margin(c["f_s"], c["f_dv"], c["f_v"])
                        gap0 = equilibrium(lin_fn(c), 15.0, 1.0, 150.0)
                        lin_rows.append({**base, **c, "m_hat": mh, "amp_hat": amplification(lin_fn(c), 15.0, gap0)})
                    if rep < mlp_seeds:
                        net = MLP(Xn.mean(0), Xn.std(0), seed=rep)
                        vloss = net.train(Xn, y, steps=mlp_steps, seed=rep)
                        j = mlp_margin(net, X)
                        mh = margin(j["f_s"], j["f_dv"], j["f_v"]) if j["n_eq"] else np.nan
                        gap0 = equilibrium(net, 15.0, 1.0, 150.0)
                        mlp_rows.append({**base, **j, "m_hat": mh, "val_mse": vloss, "amp_hat": amplification(net, 15.0, gap0)})
            log(f"E2 {rname} rep done ({time.time() - t0:.0f}s)")
        # analytic check on one dataset per regime (sample moments) at both eta, alpha in {1, .5}
        rng = np.random.default_rng(np.random.SeedSequence([99, int(round(m * 1e4)) + 10 ** 6]))
        X, a, _ = simulate(f_true, law, n_runs, T, rng)
        sd_v = float(X[:, 2].std())
        for eta in ETAS:
            for arm, alpha in (("corrected", 1.0), ("partial", ALPHA)):
                Xp, yp, d = make_arm(X, a, "plain", eta, sd_v, 99)
                _, yc, _ = make_arm(X, a, arm, eta, sd_v, 99)
                wp, wc = fit_linear(Xp, yp), fit_linear(Xp, yc)
                emp = np.array([wc[k] - wp[k] for k in ("f_s", "f_dv", "f_v")])
                pred = analytic_shift(Xp, d, DT, alpha)
                sig2 = (eta * sd_v) ** 2
                ana_rows.append({"regime": rname, "eta": eta, "arm": arm, "alpha": alpha, "max_abs_err": float(np.abs(emp - pred).max()),
                                 **{f"emp_{k}": e for k, e in zip(("f_s", "f_dv", "f_v"), emp)},
                                 **{f"pred_{k}": e for k, e in zip(("f_s", "f_dv", "f_v"), pred)},
                                 "pop_pred_f_v_if_uncorrelated": float(alpha * sig2 / DT / (sd_v ** 2 + sig2))})
    pd.DataFrame(lin_rows).to_csv(out / "linear.csv", index=False)
    pd.DataFrame(mlp_rows).to_csv(out / "mlp.csv", index=False)
    pd.DataFrame(ana_rows).to_csv(out / "analytic.csv", index=False)
    v = verdicts(out)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1, default=float), encoding="utf-8")
    return v


# ------------------------------------------------------------------ verdicts / tables
def _rates(g: pd.DataFrame) -> dict:
    mt = g.m_true.iloc[0]
    ok = np.isfinite(g.m_hat)
    stable_hat = g.m_hat >= 0
    return {"n": int(len(g)), "m_hat_mean": float(g.m_hat[ok].mean()) if ok.any() else np.nan,
            "false_stable": float((stable_hat & ok).mean()) if mt < 0 else np.nan,
            "false_unstable": float((~stable_hat & ok).mean()) if mt >= 0 else np.nan,
            "f_s": float(g.f_s.mean()), "f_dv": float(g.f_dv.mean()), "f_v": float(g.f_v.mean()),
            "amp_hat_med": float(np.nanmedian(g.amp_hat)) if g.amp_hat.notna().any() else np.nan,
            "amp_true": float(g.amp_true.iloc[0])}


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rg, eta, arm), g in df.groupby(["regime", "eta", "arm"], sort=False):
        rows.append({"regime": rg, "eta": eta, "arm": arm, **_rates(g)})
    return pd.DataFrame(rows)


def _shift(df, regime, eta, arm, ref="plain"):
    a = df[(df.regime == regime) & (df.eta == eta) & (df.arm == arm)].set_index("rep").m_hat
    b = df[(df.regime == regime) & (df.eta == eta) & (df.arm == ref)].set_index("rep").m_hat
    return (a - b).dropna()


def verdicts_for(df: pd.DataFrame) -> dict:
    v = {}
    eta = 0.05
    ups, fs_near = [], None
    for rg in df.regime.unique():
        sh = _shift(df, rg, eta, "corrected")
        v[f"shift_corr_minus_plain[{rg}]"] = float(sh.mean()) if len(sh) else np.nan
        v[f"frac_up[{rg}]"] = float((sh > 0).mean()) if len(sh) else np.nan
        ups.append(len(sh) > 0 and (sh > 0).mean() >= 0.9)
        shs = _shift(df, rg, eta, "sham")
        v[f"shift_sham_minus_plain[{rg}]"] = float(shs.mean()) if len(shs) else np.nan
    fsr = {a: _rates(df[(df.regime == "near") & (df.eta == eta) & (df.arm == a)]).get("false_stable") if len(df[(df.regime == "near") & (df.eta == eta) & (df.arm == a)]) else np.nan
           for a in ("plain", "corrected", "sham", "partial", "clean")}
    v["false_stable_near"] = fsr
    p1 = bool(all(ups) and np.isfinite(fsr["corrected"]) and fsr["corrected"] - fsr["plain"] >= 0.2)
    sc = [abs(v[f"shift_sham_minus_plain[{rg}]"]) < 0.25 * abs(v[f"shift_corr_minus_plain[{rg}]"]) for rg in df.regime.unique()
          if np.isfinite(v[f"shift_corr_minus_plain[{rg}]"])]
    p2 = bool(all(sc) and sc and abs(fsr["sham"] - fsr["plain"]) <= 0.1)
    st = df[(df.regime == "stable") & (df.eta == eta)]
    fu = {a: _rates(st[st.arm == a])["false_unstable"] for a in ("plain", "corrected", "sham", "partial") if len(st[st.arm == a])}
    v["false_unstable_stable_regime"] = fu
    p4 = bool(fu and all(x <= 0.1 for x in fu.values()))
    return {"P1": "HOLDS" if p1 else "FAILS", "P2": "HOLDS" if p2 else "FAILS", "P4": "HOLDS" if p4 else "FAILS", "detail": v}


def verdicts(out: Path) -> dict:
    out = Path(out)
    res = {}
    lin = pd.read_csv(out / "linear.csv")
    res["linear"] = verdicts_for(lin)
    if (out / "mlp.csv").exists():
        res["mlp"] = verdicts_for(pd.read_csv(out / "mlp.csv"))
    ana = pd.read_csv(out / "analytic.csv")
    res["P3"] = "HOLDS" if float(ana.max_abs_err.max()) < 1e-6 else "FAILS"
    res["P3_max_err"] = float(ana.max_abs_err.max())
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "Results" / "stage12" / "E2"))
    ap.add_argument("--n-rep", type=int, default=20)
    ap.add_argument("--n-runs", type=int, default=40)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--mlp-seeds", type=int, default=5)
    ap.add_argument("--mlp-steps", type=int, default=4000)
    a = ap.parse_args(argv)
    v = run_e2(Path(a.out), a.n_rep, a.n_runs, a.T, a.mlp_seeds, a.mlp_steps)
    print(json.dumps({k: v[k] for k in ("P3", "P3_max_err")}), {k: v["linear"][k] for k in ("P1", "P2", "P4")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
