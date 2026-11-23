"""Raw-file audit of an openACC campaign (no events, dips, D or labels).

Per file: metadata, columns per car, time base, missing values, Driver values, speed and gap ranges,
the gap-rate versus speed-difference check per gap, and a smoothing check on speed. Per campaign:
the data-quality exclusion rules of Docs/prereg.md (Configs/campaigns.toml, [exclusion_rules]).

Smoothing check. A speed series measured at 10 Hz has some power in its increments up to the 5 Hz
Nyquist frequency. A series interpolated from 3-5 Hz with cubic or B-splines has almost none above
the original Nyquist frequency (1.5-2.5 Hz). We report the share of the power of the speed increments
(Welch spectrum of diff(v)) above 2 Hz, per car, pooled per file.

Usage:  python -m phantomjam.audit_campaign --all   -> Results/stats/<campaign>/audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, welch

from phantomjam.config import load_config, resolve
from phantomjam.load_campaign import (campaign_files, car_columns, direct_pairs, read_generic,
                                      regular_stretches)
from phantomjam.load_openacc import platoon_files, read_platoon

HF_CUT_HZ = 2.0
MIN_STRETCH_S = 60.0


def _stretches(t, ok, dt, min_len):
    return [(a, b) for a, b in regular_stretches(t, ok, dt) if b - a >= min_len]


def hf_share(v: np.ndarray, t: np.ndarray, dt: float) -> tuple[float, float]:
    """(power share of diff(v) above HF_CUT_HZ, seconds used) over regular stretches >= 60 s."""
    num = den = used = 0.0
    for a, b in _stretches(t, np.isfinite(v), dt, int(MIN_STRETCH_S / dt)):
        f, p = welch(np.diff(v[a:b]), fs=1 / dt, nperseg=256)
        num += p[f > HF_CUT_HZ].sum() * (b - a)
        den += p.sum() * (b - a)
        used += (b - a) * dt
    return (num / den if den > 0 else float("nan")), used


def gap_check(df: pd.DataFrame, pos: int, dt: float, sg: dict, vmin: float) -> dict:
    """SG gap rate of IVS_{pos-1} against Speed_{pos-1} - Speed_pos, follower speed > vmin."""
    t = df["Time"].to_numpy()
    vl = df[f"Speed{pos - 1}"].to_numpy(float)
    v = df[f"Speed{pos}"].to_numpy(float)
    g = df[f"IVS{pos - 1}"].to_numpy(float)
    ok = np.isfinite(vl) & np.isfinite(v) & np.isfinite(g)
    sd, dv = [], []
    for a, b in _stretches(t, ok, dt, sg["window"]):
        s = savgol_filter(g[a:b], sg["window"], sg["polyorder"], deriv=1, delta=dt)
        m = v[a:b] > vmin
        sd.append(s[m])
        dv.append((vl[a:b] - v[a:b])[m])
    if not sd or sum(len(x) for x in sd) < 3:
        return {"n": 0, "r": None, "rmse": None, "sxx": 0, "syy": 0, "sxy": 0, "sx": 0, "sy": 0}
    sd, dv = np.concatenate(sd), np.concatenate(dv)
    r = float(np.corrcoef(sd, dv)[0, 1])
    return {"n": int(len(sd)), "r": r, "rmse": float(np.sqrt(np.mean((sd - dv) ** 2))),
            "share_abs_err_over_0.2": float(np.mean(np.abs(sd - dv) > 0.2)),
            # sums for the pooled campaign correlation
            "sx": float(sd.sum()), "sy": float(dv.sum()), "sxx": float((sd ** 2).sum()),
            "syy": float((dv ** 2).sum()), "sxy": float((sd * dv).sum())}


def pooled_r(checks: list[dict]) -> float | None:
    n = sum(c["n"] for c in checks)
    if n < 3:
        return None
    sx, sy = sum(c["sx"] for c in checks), sum(c["sy"] for c in checks)
    sxx, syy, sxy = (sum(c[k] for c in checks) for k in ("sxx", "syy", "sxy"))
    cov = sxy / n - sx * sy / n ** 2
    return float(cov / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2)))


def audit_file(path: Path, dt: float, sg: dict, vmin: float, astazero: bool) -> dict:
    if astazero:
        meta, df = read_platoon(path)
        meta = {**meta, "acc": str(meta["acc"])}
    else:
        meta, df = read_generic(path)
    t = df["Time"].to_numpy()
    steps = np.diff(t)
    cols = car_columns(df)
    out = {
        "meta": meta, "columns": cols, "direct_pairs": direct_pairs(cols),
        "n_cars_with_speed": len(cols["speed"]), "rows": int(len(df)),
        "t_start": float(t[0]), "t_end": float(t[-1]),
        "duration_s": float(len(df) * dt),
        "share_steps_0.1": float(np.mean(np.abs(steps - dt) < 1e-6)) if len(steps) else None,
        "n_time_breaks": int(np.sum(np.abs(steps - dt) >= 1e-6)),
        "largest_step_s": float(steps.max()) if len(steps) else None,
        "nan_counts": {c: int(df[c].isna().sum()) for c in df.columns
                       if (c.startswith("Speed") or c.startswith("IVS")) and df[c].isna().any()},
        "driver_values": {f"Driver{i}": df[f"Driver{i}"].astype(str).str.strip().value_counts()
                          .to_dict() for i in cols["driver"]},
        "speed_range": {f"Speed{i}": [float(np.nanmin(df[f"Speed{i}"])),
                                      float(np.nanmax(df[f"Speed{i}"]))] for i in cols["speed"]},
        "ivs_range": {f"IVS{i}": [float(np.nanmin(df[f"IVS{i}"])), float(np.nanmax(df[f"IVS{i}"]))]
                      for i in cols["ivs"]},
        "ivs_negative": {f"IVS{i}": int((df[f"IVS{i}"] < 0).sum()) for i in cols["ivs"]},
        "ivs_over_120": {f"IVS{i}": int((df[f"IVS{i}"] > 120).sum()) for i in cols["ivs"]},
        "gap_check": {f"pair{p}": gap_check(df, p, dt, sg, vmin) for p in direct_pairs(cols)},
    }
    hf = {f"Speed{i}": hf_share(df[f"Speed{i}"].to_numpy(float), t, dt) for i in cols["speed"]}
    out["hf_share_speed_increments"] = {k: v[0] for k, v in hf.items()}
    return out


def audit_campaign(name: str, camps: dict, cfg: dict) -> dict:
    c = camps["campaign"][name]
    rules = camps["exclusion_rules"]
    dt, sg = cfg["sampling"]["dt"], cfg["savgol"]
    astazero = c["loader"] == "astazero"
    files = platoon_files(resolve(c["raw_dir"])) if astazero else campaign_files(c)
    per_file = {f.name: audit_file(f, dt, sg, rules["corr_min_follower_speed"], astazero)
                for f in files}
    checks = [g for a in per_file.values() for g in a["gap_check"].values()]
    rs = [g["r"] for g in checks if g["r"] is not None]
    has_gap = any(a["columns"]["ivs"] for a in per_file.values())
    per_car_speed = all(a["n_cars_with_speed"] >= 2 for a in per_file.values()) and any(
        a["direct_pairs"] for a in per_file.values())
    max_followers = max(len(a["direct_pairs"]) for a in per_file.values())
    r_pool = pooled_r(checks)
    w_hf = [(v, a["duration_s"]) for a in per_file.values()
            for v in a["hf_share_speed_increments"].values() if v == v]
    summary = {
        "n_files": len(per_file),
        "has_gap_column": has_gap,
        "has_per_car_speed": per_car_speed,
        "max_followers_in_a_file": max_followers,
        "files_with_at_least_3_followers": sum(len(a["direct_pairs"]) >= 3
                                               for a in per_file.values()),
        "gap_dv_r_pooled": r_pool,
        "gap_dv_r_min_pair": min(rs) if rs else None,
        "gap_dv_r_median_pair": float(np.median(rs)) if rs else None,
        "gap_dv_share_abs_err_over_0.2": (sum(g["n"] * g.get("share_abs_err_over_0.2", 0)
                                              for g in checks) / max(1, sum(g["n"] for g in checks))),
        "hf_share_median": float(np.median([v for v, _ in w_hf])) if w_hf else None,
        "hours_platoon": sum(a["duration_s"] for a in per_file.values()) / 3600,
    }
    fails = []
    if rules["require_gap_column"] and not has_gap:
        fails.append("no gap column")
    if rules["require_per_car_speed"] and not per_car_speed:
        fails.append("no per-car speed")
    if max_followers < rules["min_followers"]:
        fails.append(f"fewer than {rules['min_followers']} followers (at most {max_followers})")
    if r_pool is None or r_pool < rules["min_gap_dv_correlation"]:
        fails.append(f"gap-rate vs dv correlation {r_pool if r_pool is None else round(r_pool, 4)}"
                     f" < {rules['min_gap_dv_correlation']}")
    summary["passes"] = not fails
    summary["fails"] = fails
    return {"campaign": name, "summary": summary, "files": per_file}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data-config", default="Configs/data.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    cfg, camps = load_config(args.data_config), load_config(args.campaigns)
    names = list(camps["campaign"]) if args.all else args.campaign
    for name in names:
        res = audit_campaign(name, camps, cfg)
        out = resolve(f"Results/stats/{name}/audit.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=str))
        s = res["summary"]
        print(f"{name:22s} files {s['n_files']:3d}  max followers {s['max_followers_in_a_file']:2d}"
              f"  r pooled {s['gap_dv_r_pooled']}  hf {s['hf_share_median']}  "
              f"{'PASS' if s['passes'] else 'FAIL: ' + '; '.join(s['fails'])}")


if __name__ == "__main__":
    main()
