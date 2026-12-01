"""IDM calibration by closed-loop rollout (canonical protocol of baseline3_idm.py, numpy only).

Canonical (Configs/baselines.toml [baseline3_idm], src baseline3_idm.py): per controller type, differential evolution (seed 0, scipy
defaults) on the pooled SPEED RMSE of free rollouts of every training chunk behind the recorded leader (v0, T, s0, a, b; delta = 4;
bounds v0 [15,45], T [.5,4], s0 [.5,8], a [.1,4], b [.1,5]; gap denominator clipped at 1 mm; speed floor 0; dt .1, semi-implicit Euler).
Differences here (scipy's compiled modules are blocked on this machine): the objective is vectorised over the DE population and the
chunks; DE is re-implemented with scipy's default settings (best1bin, popsize 15*5, mutation (0.5,1) dithered, recombination 0.7,
tol 0.01, maxiter 1000, latin-hypercube init, deferred updating) but WITHOUT the final L-BFGS-B polish. Same code fits per type and
per (type x follower vehicle) on the given training frame. Replay uses the canonical stage-0 IDM law (idm_check.IDMSystem).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

DT = 0.1
NAMES = ("v0_mps", "T_s", "s0_m", "a_mps2", "b_mps2")
BOUNDS = ((15.0, 45.0), (0.5, 4.0), (0.5, 8.0), (0.1, 4.0), (0.1, 5.0))
DELTA = 4.0
EPS_REPLAY = 1e-6


# ------------------------------------------------------------------ chunk arrays
def chunk_arrays(frame):
    """Padded (C, Lmax) arrays of the 0.1 s-grid chunks of a training frame: vl, xl, observed speed, gap0, lengths."""
    chunks = []
    for _, g in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        g = g.sort_values("t")
        if len(g) < 2 or not np.allclose(np.diff(g["t"].to_numpy(float)), DT, atol=0.02):
            continue
        chunks.append(g)
    if not chunks:
        raise ValueError("no usable IDM training chunks")
    lengths = np.array([len(g) for g in chunks], np.int64)
    L = int(lengths.max())
    vl, xl, obs = (np.zeros((len(chunks), L)) for _ in range(3))
    gap0 = np.empty(len(chunks))
    for j, g in enumerate(chunks):
        n = len(g)
        vl[j, :n], xl[j, :n], obs[j, :n] = g["v_lead"], g["x_lead"], g["v"]
        gap0[j] = g["gap"].iloc[0]
    return vl, xl, obs, gap0, lengths


def rollout_rmse(P, arrays) -> np.ndarray:
    """Pooled speed RMSE of every parameter row of P (n_pop, 5) on the chunk arrays (same arithmetic as baseline3 rollout_sse)."""
    vl, xl, obs, gap0, lengths = arrays
    P = np.atleast_2d(np.asarray(P, float))
    n, C = len(P), len(lengths)
    v0, T, s0, a, b = (P[:, i][:, None] for i in range(5))
    sab = 2.0 * np.sqrt(a * b)
    v = np.broadcast_to(obs[:, 0], (n, C)).copy()
    x = np.broadcast_to(xl[:, 0] - gap0, (n, C)).copy()
    total = np.zeros(n)
    with np.errstate(all="ignore"):
        for k in range(vl.shape[1] - 1):
            act = (k < lengths - 1)
            if not act.any():
                break
            den = np.maximum(xl[:, k] - x, 0.001)
            star = s0 + np.maximum(0.0, v * T + v * (v - vl[:, k]) / sab)
            acc = a * (1.0 - (v / v0) ** 4 - (star / den) ** 2)
            v = np.maximum(0.0, v + DT * acc)
            x = x + DT * v
            err = v - obs[:, k + 1]
            total += np.where(act, err * err, 0.0).sum(1)
    r = np.sqrt(total / lengths.sum())
    return np.where(np.isfinite(r), r, np.inf)


# ------------------------------------------------------------------ differential evolution (scipy defaults, no polish)
def differential_evolution(fun, bounds=BOUNDS, seed=0, popsize=15, maxiter=1000, tol=0.01, mutation=(0.5, 1.0),
                           recombination=0.7):
    """scipy best1bin / deferred updating. fun maps (n, d) -> (n,). Returns dict(x, fun, nit, nfev, success, message)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
    d = len(lo)
    n = popsize * d
    seg = 1.0 / n                                                      # latin hypercube
    u = seg * rng.uniform(size=(n, d)) + np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    pop01 = np.empty_like(u)
    for j in range(d):
        pop01[:, j] = u[rng.permutation(n), j]
    pop = lo + pop01 * (hi - lo)
    en = np.asarray(fun(pop), float)
    nfev = n
    best = int(np.argmin(en))
    msg, ok, nit = "maxiter reached", False, 0
    for nit in range(1, maxiter + 1):
        F = rng.uniform(mutation[0], mutation[1])
        r = np.stack([rng.permutation(n)[:2] for _ in range(n)])       # two distinct random members per trial
        mutant = pop[best][None, :] + F * (pop[r[:, 0]] - pop[r[:, 1]])
        cross = rng.uniform(size=(n, d)) < recombination
        cross[np.arange(n), rng.integers(0, d, n)] = True
        trial = np.where(cross, mutant, pop)
        bad = (trial < lo) | (trial > hi)
        trial = np.where(bad, lo + rng.uniform(size=(n, d)) * (hi - lo), trial)
        et = np.asarray(fun(trial), float)
        nfev += n
        better = et < en
        pop[better], en[better] = trial[better], et[better]
        best = int(np.argmin(en))
        if np.std(en) <= tol * abs(np.mean(en)) and np.isfinite(np.mean(en)):
            msg, ok = "converged (population energy std <= tol * |mean|)", True
            break
    return {"x": pop[best].copy(), "fun": float(en[best]), "nit": nit, "nfev": nfev, "success": ok, "message": msg}


def fit_idm(frame, seed: int = 0, maxiter: int = 1000, popsize: int = 15) -> dict:
    """Fit one IDM on the training frame (rows of one slot). Deterministic given the frame and seed."""
    arrays = chunk_arrays(frame)
    t0 = time.perf_counter()
    res = differential_evolution(lambda P: rollout_rmse(P, arrays), seed=seed, maxiter=maxiter, popsize=popsize)
    p = res["x"]
    return {"parameters": p.tolist(), "parameter_names": list(NAMES), "train_speed_rmse": res["fun"],
            "n_train_rows": int(len(frame)), "n_chunks": int(len(arrays[-1])), "seconds": time.perf_counter() - t0,
            "converged": bool(res["success"]), "message": res["message"], "generations": int(res["nit"]),
            "evaluations": int(res["nfev"]), "optimizer_seed": int(seed), "polish": False,
            "at_bound": [bool(np.isclose(x, lo, atol=1e-4) or np.isclose(x, hi, atol=1e-4)) for x, (lo, hi) in zip(p, BOUNDS)]}


# ------------------------------------------------------------------ replay law (stage0 idm_check.IDMSystem formula, one slot)
class IDMSlot:
    """Callable x[n,3] = [gap, dv, v] (dv = v_lead - v) -> a[n] float32. Same formula as stage0.idm_check.IDMSystem."""

    def __init__(self, params):
        self.p = np.asarray(params, np.float32)

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        v0, T, s0, a, b = (np.float32(q) for q in self.p)
        gap = np.maximum(x[:, 0], np.float32(EPS_REPLAY))
        speed = np.maximum(x[:, 2], np.float32(0))
        desired = s0 + np.maximum(np.float32(0), speed * T - speed * x[:, 1] / (np.float32(2) * np.sqrt(a * b)))
        acc = a * (np.float32(1) - (speed / v0) ** np.float32(DELTA) - (desired / gap) ** np.float32(2))
        return acc.astype(np.float32)


def save_fit(d: Path, fit: dict, extra: dict | None = None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "fit.json").write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps({**fit, **(extra or {})}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(d / "manifest.json")


def is_complete(d: Path) -> bool:
    return (Path(d) / "manifest.json").exists() and (Path(d) / "fit.json").exists()


def load_slot(d: Path) -> IDMSlot:
    return IDMSlot(json.loads((Path(d) / "fit.json").read_text())["parameters"])
