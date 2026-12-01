"""Shared registered direct-leader replay. All event pairs advance in one batch."""
import numpy as np
import pandas as pd
import torch
from phantomjam.dip_rules import car_dip_rule
from phantomjam.learn_data import TYPES

DT = 0.1


def event_series(pairs, event):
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
    """Use canonical dip implementation; simulated still-falling trajectories remain scored."""
    kf = int(np.argmin(abs(t - event.t_fall)))
    if version in (3, 4):
        ka = int(np.argmin(abs(t - float(event.t_arr3))))
        rule = "R2" if version == 4 else "R0"
        dip = car_dip_rule(v, np.isfinite(v), 0, kf, ka, len(v)-1, len(v)-1, rule)
        depth, falling = dip["depth"], dip["still_falling"]
    else:
        depth = float(v[:kf].mean() - v[kf:].min())
        falling = bool(v[-1] < v[kf:-1].min())
    return float(depth / event.lead_depth), bool(falling)


def replay_events(model, pairs, events, device="cpu", return_trajectories=False,
                  version=4, noise=None, seed=0):
    """Model accepts physical x=[gap,dv,v], c integer. Failures retained with NaN D_hat.

    Noise, if supplied: {controller_name: {'rho':..., 'sigma':...}} with sigma stationary SD.
    Return predictions, or (predictions, trajectories) when requested. No gradients or drift noise
    unless noise is explicitly supplied (registered noise audit uses drift only).
    """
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
    vl = np.zeros((n, length), np.float32)
    xl = np.zeros_like(vl)
    lens = np.array([len(f) for f in frames])
    for j, f in enumerate(frames):
        vl[j, :len(f)] = f.v_lead
        xl[j, :len(f)] = f.x_lead
        vl[j, len(f):] = f.v_lead.iloc[-1]
        xl[j, len(f):] = f.x_lead.iloc[-1]
    c = torch.tensor([TYPES.index(str(events.iloc[i].controller_type)) for i in good],
                     dtype=torch.long, device=device)
    v = torch.tensor([f.v.iloc[0] for f in frames], dtype=torch.float32, device=device)
    x = torch.tensor([f.x_lead.iloc[0]-f.gap.iloc[0] for f in frames], dtype=torch.float32, device=device)
    vl, xl = torch.as_tensor(vl, device=device), torch.as_tensor(xl, device=device)
    vv = torch.empty((n, length), device=device)
    gg = torch.empty_like(vv)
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
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for k in range(length-1):
            a = model(torch.stack((xl[:, k]-x, vl[:, k]-v, v), dim=1), c).reshape(-1)
            if noise is not None:
                a = a + torch.as_tensor(xi, dtype=a.dtype, device=device)
                xi = rho*xi + sig*np.sqrt(1-rho*rho)*rng.normal(size=n)
            v = torch.clamp_min(v + DT*a, 0)
            x = x + DT*v
            vv[:, k+1] = v
            gg[:, k+1] = xl[:, k+1] - x
    vv, gg = vv.cpu().numpy(), gg.cpu().numpy()
    trajectories = []
    for j, (i, f) in enumerate(zip(good, frames)):
        l = lens[j]
        v, gap, t = vv[j, :l], gg[j, :l], f.t.to_numpy(float)
        rows[i]["non_positive_gap"] = bool(np.any(gap <= 0))
        rows[i]["speed_rmse"] = float(np.sqrt(np.mean((v-f.v.to_numpy())**2)))
        rows[i]["gap_rmse"] = float(np.sqrt(np.mean((gap-f.gap.to_numpy())**2)))
        if np.isfinite(v).all() and np.isfinite(gap).all():
            try:
                rows[i]["D_hat"], rows[i]["still_falling"] = measured_prediction(v, t, events.iloc[i], version)
                rows[i]["failed"] = False
            except ValueError as exc:
                rows[i]["failure_reason"] = str(exc)
        else:
            rows[i]["failure_reason"] = "non-finite simulated state"
        if return_trajectories:
            trajectories.append({"event_id": rows[i]["event_id"], "pair_id": rows[i]["pair_id"],
                                 "t": t.tolist(), "recorded_v": f.v.tolist(), "leader_v": f.v_lead.tolist(),
                                 "predicted_v": v.tolist(), "recorded_gap": f.gap.tolist(), "predicted_gap": gap.tolist()})
    pred = pd.DataFrame(rows)
    return (pred, trajectories) if return_trajectories else pred
