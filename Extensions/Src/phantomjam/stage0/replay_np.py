"""numpy port of phantomjam.replay.replay_events (the canonical, registered direct-leader replay).

Same semantics as work/Src/phantomjam/replay.py (which cannot be imported here because it imports
torch): event_series boundary checks, float32 state, leader x_lead / v_lead from the pair table,
v = max(v + dt*a, 0), x += dt*v, gap = x_lead - x, R2 dip through dip_rules.car_dip_rule (version 4),
failures retained with NaN D_hat and a reason, non_positive_gap flag, still_falling flag, speed/gap RMSE.

Model interface: f(x[n,3] physical [gap, dv, v], c[n] int index into TYPES) -> a[n].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phantomjam.dip_rules import car_dip_rule

DT = 0.1
TYPES = ("human", "ACC-min", "ACC-max")


def event_series(pairs: pd.DataFrame, event) -> pd.DataFrame:
    """Concatenate chunks on the recorded time grid, never across a missing sample."""
    end = float(event.foll_search_end if "foll_search_end" in event else event.window_end)
    f = pairs[(pairs.run_id == event.run_id) & (pairs.position == event.position)
              & (pairs.t >= event.window_start - 1e-5) & (pairs.t <= end + 1e-5)]
    f = f.sort_values("t").drop_duplicates("t")
    t = f.t.to_numpy(float)
    if len(t) < 2 or abs(t[0] - event.window_start) > 1e-4 or abs(t[-1] - end) > 1e-4:
        raise ValueError("recorded replay boundary missing from pair table")
    if not np.allclose(np.diff(t), DT, atol=1e-5):
        raise ValueError("recorded replay contains a time-grid gap")
    return f


def measured_prediction(v, t, event, version=4):
    kf = int(np.argmin(abs(t - event.t_fall)))
    if version in (3, 4):
        ka = int(np.argmin(abs(t - float(event.t_arr3))))
        rule = "R2" if version == 4 else "R0"
        dip = car_dip_rule(v, np.isfinite(v), 0, kf, ka, len(v) - 1, len(v) - 1, rule)
        depth, falling = dip["depth"], dip["still_falling"]
    else:
        depth = float(v[:kf].mean() - v[kf:].min())
        falling = bool(v[-1] < v[kf:-1].min())
    return float(depth / event.lead_depth), bool(falling)


def replay_events(model, pairs, events, return_trajectories=False, version=4, noise=None, seed=0,
                  dtype=np.float32):
    """Failures are retained with NaN D_hat; nothing is dropped. `dtype` float32 = canonical."""
    events = events.reset_index(drop=True)
    rows, frames, good = [], [], []
    for i, ev in events.iterrows():
        r = {"event_id": ev.event_id, "pair_id": ev.pair_id, "D_hat": np.nan,
             "failed": True, "failure_reason": "", "non_positive_gap": False,
             "still_falling": False, "speed_rmse": np.nan, "gap_rmse": np.nan}
        try:
            f = event_series(pairs, ev)
            frames.append(f)
            good.append(i)
        except (ValueError, KeyError) as exc:
            r["failure_reason"] = str(exc)
        rows.append(r)
    if not frames:
        pred = pd.DataFrame(rows)
        return (pred, []) if return_trajectories else pred
    n, length = len(frames), max(map(len, frames))
    vl = np.zeros((n, length), dtype)
    xl = np.zeros_like(vl)
    lens = np.array([len(f) for f in frames])
    for j, f in enumerate(frames):
        vl[j, :len(f)] = f.v_lead
        xl[j, :len(f)] = f.x_lead
        vl[j, len(f):] = f.v_lead.iloc[-1]
        xl[j, len(f):] = f.x_lead.iloc[-1]
    c = np.array([TYPES.index(str(events.iloc[i].controller_type)) for i in good], dtype=np.int64)
    v = np.array([f.v.iloc[0] for f in frames], dtype=dtype)
    x = np.array([f.x_lead.iloc[0] - f.gap.iloc[0] for f in frames], dtype=dtype)
    vv = np.empty((n, length), dtype)
    gg = np.empty_like(vv)
    vv[:, 0] = v
    gg[:, 0] = xl[:, 0] - x
    rng = np.random.default_rng(seed)
    rho, sig = np.zeros(n), np.zeros(n)
    if noise is not None:
        for j, i in enumerate(good):
            p = noise[str(events.iloc[i].controller_type)]
            rho[j], sig[j] = p["rho"], p["sigma"]
        if np.any(abs(rho) >= 1) or np.any(sig < 0):
            raise ValueError("AR(1) requires |rho|<1 and stationary sigma>=0")
    xi = rng.normal(size=n) * sig
    dt = dtype(DT)
    zero = dtype(0)
    for k in range(length - 1):
        a = np.asarray(model(np.stack((xl[:, k] - x, vl[:, k] - v, v), axis=1), c)).reshape(-1)
        a = a.astype(dtype, copy=False)
        if noise is not None:
            a = a + xi.astype(a.dtype)
            xi = rho * xi + sig * np.sqrt(1 - rho * rho) * rng.normal(size=n)
        v = np.maximum(v + dt * a, zero).astype(dtype)   # np.maximum propagates NaN, like clamp_min
        x = (x + dt * v).astype(dtype)
        vv[:, k + 1] = v
        gg[:, k + 1] = xl[:, k + 1] - x
    trajectories = []
    for j, (i, f) in enumerate(zip(good, frames)):
        l = lens[j]
        v_, gap, t = vv[j, :l], gg[j, :l], f.t.to_numpy(float)
        rows[i]["non_positive_gap"] = bool(np.any(gap <= 0))
        rows[i]["speed_rmse"] = float(np.sqrt(np.mean((v_ - f.v.to_numpy()) ** 2)))
        rows[i]["gap_rmse"] = float(np.sqrt(np.mean((gap - f.gap.to_numpy()) ** 2)))
        if np.isfinite(v_).all() and np.isfinite(gap).all():
            try:
                rows[i]["D_hat"], rows[i]["still_falling"] = measured_prediction(v_, t, events.iloc[i], version)
                rows[i]["failed"] = False
            except ValueError as exc:
                rows[i]["failure_reason"] = str(exc)
        else:
            rows[i]["failure_reason"] = "non-finite simulated state"
        if return_trajectories:
            trajectories.append({"event_id": rows[i]["event_id"], "pair_id": rows[i]["pair_id"],
                                 "t": t.tolist(), "recorded_v": f.v.tolist(),
                                 "leader_v": f.v_lead.tolist(), "predicted_v": v_.tolist(),
                                 "recorded_gap": f.gap.tolist(), "predicted_gap": gap.tolist()})
    pred = pd.DataFrame(rows)
    return (pred, trajectories) if return_trajectories else pred
