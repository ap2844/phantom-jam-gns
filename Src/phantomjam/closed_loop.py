"""EXPLORATORY closed-loop error. Definition proposed 1 Dec 2026, NOT agreed by the team.

Definition (as proposed, word for word):
    Non-overlapping 60 s windows from each test chunk of by_run_time_blocks, pair mode, recorded
    leader, initial gap and speed recorded. Models: B3; B4 (noise on, seeds 0 to 19, its existing
    AR(1) start rule, mean of the per-seed metrics); registered B5; main model early (noise off; each
    seed and the mean of per-seed metrics). Metrics per type and pooled: gap RMSE, speed RMSE, share of
    windows with a collision (gap <= 0), share completed. Intervals by resampling chunks within type,
    seed 0, 1000 resamples.

Operational reading (fixed here, before any result):
- Test chunks: rows labelled "test" by phantomjam.splits.assign_split with
  Configs/splits/by_run_time_blocks.toml; a chunk is one chunk_id of the pair table (60 s to under
  120 s, never across a dropped sample). A chunk is cut further at any break of the 0.1 s grid.
- Window: 600 consecutive samples (60.0 s of data at 10 Hz) starting at the chunk's first sample, then
  every 600 samples; a remainder shorter than 600 samples is not used. Windows never share a sample.
- Simulation: the follower starts at the recorded gap and speed of the window's first sample and is
  advanced 599 steps against the recorded direct leader (x_lead, v_lead), semi-implicit Euler at
  0.1 s, speed clipped at 0, the same update as phantomjam.idm_replay.simulate_pair. The simulation is
  never stopped or reset inside a window (also not after a collision).
- Gap RMSE and speed RMSE of one window: root mean square of (simulated - recorded) over the 599
  simulated samples (the first sample is the recorded state and is left out).
- Collision: any simulated gap <= 0 m in the window.
- Completed: every simulated speed and gap of the window is finite (the simulation did not break down
  numerically). RMSEs are averaged over completed windows only.
- Per type: the mean over that type's windows (each window weighs the same); pooled: the mean over all
  windows of all types. Shares are the fraction of windows.
- Multi-seed models (B4 seeds 0 to 19, noise on; main model early seeds 0 to 4, noise off): the metric
  of each seed, then the mean over seeds. B4's AR(1) state starts in its stationary law in every
  window (its existing start rule), stream SeedSequence([seed, type index, window index]).
- Intervals: 1000 resamples (numpy default_rng(0)); in each, the chunks of every type are drawn with
  replacement within the type (as many as the type has) and carry all their windows; the same draws
  serve every model. 95% percentile intervals.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

DT = 0.1
WINDOW_SAMPLES = 600
TYPES = ("human", "ACC-min", "ACC-max")
METRICS = ("gap_rmse", "speed_rmse", "collision", "completed")
EPS = 1e-6           # as phantomjam.idm


@dataclass
class Windows:
    ctype: str
    chunk_id: np.ndarray      # (n,) str
    run_id: np.ndarray
    t0: np.ndarray            # (n,) start time
    x_lead: np.ndarray        # (n, W)
    v_lead: np.ndarray
    gap: np.ndarray
    v: np.ndarray

    def __len__(self):
        return len(self.chunk_id)


def make_windows(pairs: pd.DataFrame, split_labels: pd.Series, window: int = WINDOW_SAMPLES,
                 max_per_type: int | None = None, types=TYPES) -> dict[str, Windows]:
    """Non-overlapping windows of `window` samples from every test chunk, per controller type."""
    test = pairs[split_labels.reindex(pairs.index).to_numpy() == "test"]
    out = {}
    for ctype in types:
        sub = test[test["controller_type"].astype(str) == ctype]
        recs = []
        for chunk_id, g in sub.groupby("chunk_id", sort=True, observed=True):
            if max_per_type is not None and len(recs) >= max_per_type:
                break
            g = g.sort_values("t")
            t = g["t"].to_numpy(dtype=float)
            cuts = np.flatnonzero(np.abs(np.diff(t) - DT) > 1e-6) + 1
            for seg in np.split(np.arange(len(g)), cuts):
                for k in range(len(seg) // window):
                    rows = g.iloc[seg[k * window:(k + 1) * window]]
                    recs.append((str(chunk_id), str(rows["run_id"].iloc[0]), float(rows["t"].iloc[0]),
                                 rows["x_lead"].to_numpy(float), rows["v_lead"].to_numpy(float),
                                 rows["gap"].to_numpy(float), rows["v"].to_numpy(float)))
        if max_per_type is not None:
            recs = recs[:max_per_type]
        if not recs:
            out[ctype] = Windows(ctype, np.array([], str), np.array([], str), np.array([]),
                                 *(np.empty((0, window)) for _ in range(4)))
            continue
        c, r, t0, xl, vl, gp, vv = zip(*recs)
        out[ctype] = Windows(ctype, np.array(c), np.array(r), np.array(t0), np.stack(xl), np.stack(vl),
                             np.stack(gp), np.stack(vv))
    return out


# ---------------------------------------------------------------- acceleration laws, batched
def idm_batch(p):
    """phantomjam.idm.idm_acceleration on arrays (same clipping of gap and speed)."""
    root = 2.0 * np.sqrt(p.a_mps2 * p.b_mps2)

    def f(gap, speed, dv):
        gap = np.maximum(gap, EPS)
        speed = np.maximum(speed, 0.0)
        desired = p.s0_m + np.maximum(0.0, speed * p.T_s - speed * dv / root)
        return p.a_mps2 * (1.0 - (speed / p.v0_mps) ** p.delta - (desired / gap) ** 2)
    return f


def torch_batch(model):
    """A model taking [gap, dv, v] rows, float32 forward as in mlp_replay."""
    model = model.float().eval()

    @torch.no_grad()
    def f(gap, speed, dv):
        x = torch.as_tensor(np.stack([gap, dv, speed], axis=1), dtype=torch.float32)
        return model(x).numpy().astype(float)
    return f


def ar1_noise(n: int, steps: int, rho: float, sigma: float, seed: int, type_index: int) -> np.ndarray:
    """(n, steps) AR(1) acceleration offsets, one stream per window, started in the stationary law."""
    out = np.empty((n, steps))
    sd0 = sigma / np.sqrt(1.0 - rho ** 2)
    for w in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, type_index, w]))
        xi = rng.normal(0.0, sd0)
        eta = rng.normal(0.0, sigma, steps)
        for j in range(steps):
            out[w, j] = xi
            xi = rho * xi + eta[j]
    return out


def simulate(accel, w: Windows, noise: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simulated (speed, gap), shape (n, W); column 0 is the recorded start state."""
    n, W = w.v.shape
    v = np.empty((n, W))
    g = np.empty((n, W))
    v[:, 0] = np.maximum(w.v[:, 0], 0.0)
    g[:, 0] = w.gap[:, 0]
    with np.errstate(all="ignore"):
        for j in range(W - 1):
            a = accel(g[:, j], v[:, j], w.v_lead[:, j] - v[:, j])
            if noise is not None:
                a = a + noise[:, j]
            v[:, j + 1] = np.maximum(0.0, v[:, j] + a * DT)
            g[:, j + 1] = g[:, j] + (w.x_lead[:, j + 1] - w.x_lead[:, j]) - v[:, j + 1] * DT
    return v, g


def window_metrics(v_sim, g_sim, w: Windows) -> dict[str, np.ndarray]:
    ok = np.isfinite(v_sim).all(axis=1) & np.isfinite(g_sim).all(axis=1)
    with np.errstate(invalid="ignore"):
        gap_rmse = np.sqrt(np.mean((g_sim[:, 1:] - w.gap[:, 1:]) ** 2, axis=1))
        speed_rmse = np.sqrt(np.mean((v_sim[:, 1:] - w.v[:, 1:]) ** 2, axis=1))
        collision = (g_sim[:, 1:] <= 0.0).any(axis=1)
    gap_rmse[~ok] = np.nan
    speed_rmse[~ok] = np.nan
    return {"gap_rmse": gap_rmse, "speed_rmse": speed_rmse, "collision": collision.astype(float),
            "completed": ok.astype(float)}


# ---------------------------------------------------------------- aggregation and intervals
def _agg(m: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
    """Mean over seeds of each seed's metric over windows idx. m[metric]: (n_seeds, n_windows)."""
    out = {}
    for k, a in m.items():
        sub = a[:, idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN slices -> NaN, on purpose
            per_seed = np.nanmean(sub, axis=1) if k in ("gap_rmse", "speed_rmse") else sub.mean(axis=1)
            out[k] = float(np.nanmean(per_seed)) if np.isfinite(per_seed).any() else float("nan")
    return out


def summarise(metrics: dict[str, np.ndarray], window_type: np.ndarray, window_chunk: np.ndarray,
              n_boot: int = 1000, seed: int = 0, ci: float = 0.95, types=TYPES) -> pd.DataFrame:
    """Point estimates and chunk-resampled intervals per type and pooled.

    metrics[metric]: (n_seeds, n_windows); window_type, window_chunk: (n_windows,) labels.
    """
    groups = {}
    for t in types:
        pos = np.flatnonzero(window_type == t)
        chunks = {}
        for i in pos:
            chunks.setdefault(window_chunk[i], []).append(i)
        groups[t] = [np.array(v) for _, v in sorted(chunks.items())]
    present = [t for t in types if groups[t]]
    rows = []
    point = {t: _agg(metrics, np.concatenate(groups[t])) for t in present}
    allidx = np.concatenate([np.concatenate(groups[t]) for t in present]) if present else np.array([], int)
    point["pooled"] = _agg(metrics, allidx) if present else {k: np.nan for k in metrics}
    rng = np.random.default_rng(seed)
    boots = {g: {k: [] for k in metrics} for g in [*present, "pooled"]}
    for _ in range(n_boot):
        chosen = {}
        for t in present:
            ch = groups[t]
            pick = rng.integers(0, len(ch), size=len(ch))
            chosen[t] = np.concatenate([ch[i] for i in pick])
            for k, v in _agg(metrics, chosen[t]).items():
                boots[t][k].append(v)
        if present:
            for k, v in _agg(metrics, np.concatenate([chosen[t] for t in present])).items():
                boots["pooled"][k].append(v)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    for g in [*present, "pooled"]:
        idx = np.concatenate(groups[g]) if g != "pooled" else allidx
        r = {"group": g, "n_windows": int(len(idx)),
             "n_chunks": int(sum(len(groups[t]) for t in present)) if g == "pooled" else len(groups[g])}
        for k in metrics:
            r[k] = point[g][k]
            b = np.array(boots[g][k], dtype=float)
            b = b[np.isfinite(b)]
            r[f"{k}_lo"] = float(np.quantile(b, lo_q)) if b.size else float("nan")
            r[f"{k}_hi"] = float(np.quantile(b, hi_q)) if b.size else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def run_model(windows: dict[str, Windows], accel_by_type: dict, noise_by_type: dict | None = None):
    """Per-window metrics of one deterministic model (or one noise seed) over all windows.
    Returns (metrics dict of (n_windows,) arrays, window_type, window_chunk, window ids)."""
    m = {k: [] for k in METRICS}
    wt, wc, wid = [], [], []
    for ctype, w in windows.items():
        if not len(w):
            continue
        v, g = simulate(accel_by_type[ctype], w, None if noise_by_type is None else noise_by_type[ctype])
        for k, a in window_metrics(v, g, w).items():
            m[k].append(a)
        wt += [ctype] * len(w)
        wc += list(w.chunk_id)
        seen: dict[str, int] = {}
        for c in w.chunk_id:
            wid.append(f"{c}_w{seen.get(c, 0)}")
            seen[c] = seen.get(c, 0) + 1
    return ({k: np.concatenate(v) if v else np.array([]) for k, v in m.items()},
            np.array(wt), np.array(wc), np.array(wid))
