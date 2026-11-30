"""Stage 2 of the main model (Docs/model_spec.md sections 4 and 6): AR(1) noise fitted per controller type
and seed on the residuals of the stage-1 drift, over TRAINING chunks only.

The likelihood is the one of stochastic_ar1.kalman_loglikelihood (state [latent speed, xi], speed observed
with noise 0.02 m/s, xi AR(1) started in its stationary law, drift known). The Kalman covariance recursion
does not depend on the observations, so it is computed once per (rho, sigma) and shared by all chunks, which
makes the fit about two orders of magnitude faster than looping chunk by chunk. `check_against_reference`
asserts that both give the same log-likelihood; the optimiser, starts and bounds are those of
stochastic_ar1.fit_ar1_kalman.

    python -m phantomjam.fit_ar1_drift --out Results/main_model_early/ar1_parameters.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from .config import load_config, resolve
from .margin import double_model
from .splits import assign_split
from .stochastic_ar1 import kalman_loglikelihood
from .training_data import prepare_all_datasets

DT = 0.1
OBS_NOISE = 0.02
RHO_BOUNDS = (0.94, 0.998)          # the range named in the spec; defaults of fit_ar1_kalman
SIGMA_BOUNDS = (1e-4, 5.0)
STARTS = [(0.97, np.log(0.02)), (0.985, np.log(0.05)), (0.995, np.log(0.10))]
TYPES = ["human", "ACC-min", "ACC-max"]


def training_chunks(frame, drift_fn, dt=DT):
    """Time-ordered regular training chunks with the drift evaluated at the recorded states.
    Returns (chunks, n_dropped); a chunk is dropped if it has < 3 samples or irregular time steps."""
    chunks, dropped = [], 0
    for _, g in frame.groupby(["run_id", "chunk_id"], sort=False):
        g = g.sort_values("t")
        t = g["t"].to_numpy(dtype=np.float64)
        if len(g) < 3 or not np.allclose(np.diff(t), dt, atol=0.02):
            dropped += 1
            continue
        x = g[["gap", "dv", "v"]].to_numpy(dtype=np.float64)
        chunks.append({"v": x[:, 2].copy(), "a_drift": drift_fn(x)[:-1]})
    return chunks, dropped


def pack(chunks):
    """Pad chunks to [n_chunks, T] arrays; mask marks real innovations (step k uses v[k+1])."""
    n, T = len(chunks), max(len(c["v"]) for c in chunks)
    v = np.zeros((n, T))
    a = np.zeros((n, T - 1))
    mask = np.zeros((n, T - 1), dtype=bool)
    for i, c in enumerate(chunks):
        L = len(c["v"])
        v[i, :L] = c["v"]
        a[i, :L - 1] = c["a_drift"]
        mask[i, :L - 1] = True
    return v, a, mask


def fast_loglik(packed, rho, sigma, dt=DT, obs=OBS_NOISE):
    v, a, mask = packed
    n, steps = a.shape
    R = obs ** 2
    x1 = v[:, 0].copy()                  # latent speed
    x2 = np.zeros(n)                     # xi
    p11, p12, p22 = R, 0.0, sigma ** 2 / (1.0 - rho ** 2)
    total = 0.0
    s2 = sigma ** 2
    for k in range(steps):
        m = mask[:, k]
        if not m.any():
            break
        x1 = x1 + dt * x2 + dt * a[:, k]
        x2 = rho * x2
        q11 = p11 + 2 * dt * p12 + dt * dt * p22
        q12 = rho * (p12 + dt * p22)
        q22 = rho * rho * p22 + s2
        S = q11 + R
        innov = v[:, k + 1] - x1
        total += float(-0.5 * np.sum(m * (np.log(2 * np.pi * S) + innov ** 2 / S)))
        K1, K2 = q11 / S, q12 / S
        # unmasked update for all chunks is harmless: padded chunks no longer enter the sum
        x1 = np.where(m, x1 + K1 * innov, x1)
        x2 = np.where(m, x2 + K2 * innov, x2)
        p11, p12, p22 = q11 * R / S, q12 * R / S, q22 - q12 * q12 / S
    return total


def fit(packed):
    def objective(theta):
        ll = fast_loglik(packed, float(theta[0]), float(np.exp(theta[1])))
        return 1e100 if not np.isfinite(ll) else -ll

    fits = []
    for rho0, ls0 in STARTS:
        r = minimize(objective, x0=np.array([rho0, ls0]), method="L-BFGS-B",
                     bounds=[RHO_BOUNDS, (np.log(SIGMA_BOUNDS[0]), np.log(SIGMA_BOUNDS[1]))])
        if r.success and np.isfinite(r.fun):
            fits.append(r)
    if not fits:
        raise RuntimeError("AR(1) Kalman likelihood optimisation failed")
    best = min(fits, key=lambda r: r.fun)
    return float(best.x[0]), float(np.exp(best.x[1])), float(-best.fun)


def check_against_reference(chunks, packed, points=((0.97, 0.05), (0.995, 0.02))):
    sub = chunks[:3]
    p_sub = pack(sub)
    for rho, sig in points:
        a, b = fast_loglik(p_sub, rho, sig), kalman_loglikelihood(sub, rho, sig, dt=DT, observation_noise_mps=OBS_NOISE)
        assert abs(a - b) < 1e-6 * max(1.0, abs(b)), (a, b)


def drift_fn_for(model):
    def fn(x):
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float64)).numpy()
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="Results/models/baseline5_cf_stability_mlp")
    ap.add_argument("--out", default="Results/main_model_early/ar1_parameters.csv")
    ap.add_argument("--margin-csv", default="Results/main_model_early/margin_curves.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    pairs = pd.read_parquet(resolve(load_config("Configs/data.toml")["paths"]["pairs"]))
    ds = prepare_all_datasets(pairs, assign_split(pairs, load_config("Configs/splits/by_run_time_blocks.toml")))
    margins = pd.read_csv(resolve(args.margin_csv))
    active = margins.groupby(["type", "seed"])["sign_constraint_active"].any()

    rows = []
    for ctype in TYPES:
        for seed in args.seeds:
            model = double_model(Path(resolve(args.ckpt_dir)) / f"{ctype}_seed_{seed}.pt")
            chunks, dropped = training_chunks(ds[ctype].train, drift_fn_for(model))
            packed = pack(chunks)
            if seed == args.seeds[0]:
                check_against_reference(chunks, packed)
            rho, sigma, ll = fit(packed)
            at_bound = bool(min(abs(rho - RHO_BOUNDS[0]), abs(rho - RHO_BOUNDS[1])) < 1e-4)
            sign_active = bool(active.get((ctype, seed), False))
            reasons = (["rho>=0.99"] if rho >= 0.99 else []) + (["sign constraint active"] if sign_active else [])
            rows.append({"type": ctype, "seed": seed, "rho": rho, "sigma": sigma,
                         "stationary_sd": sigma / np.sqrt(1 - rho ** 2), "log_likelihood": ll,
                         "rho_at_bound": "yes" if at_bound else "no", "R12_flag": "yes" if reasons else "no",
                         "R12_reason": "+".join(reasons), "n_chunks": len(chunks), "n_chunks_dropped": dropped,
                         "n_steps": int(packed[2].sum())})
            print(rows[-1], flush=True)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
