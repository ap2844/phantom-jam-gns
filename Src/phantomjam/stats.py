"""Descriptive statistics of the pair table. No events, depth ratios or labels are computed here.

Usage:  python -m phantomjam.stats
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.load_openacc import CONTROLLER_TYPES, segments


def speed_sd(pairs: pd.DataFrame, fractions: list[float]) -> dict:
    """Follower-speed SD overall and per type: pooled over all rows, and within chunk
    (RMS deviation from each chunk's mean), with the noise levels each implies."""
    def one(df):
        within = np.sqrt(np.mean((df["v"] - df.groupby("chunk_id", observed=True)["v"]
                                  .transform("mean")) ** 2))
        sd = float(df["v"].std(ddof=1))
        return {"n_rows": int(len(df)), "speed_sd": sd, "speed_sd_within_chunk": float(within),
                "speed_mean": float(df["v"].mean()),
                "noise_m_per_s": {f"{100 * f:g}%": f * sd for f in fractions},
                "noise_m_per_s_within_chunk": {f"{100 * f:g}%": f * float(within) for f in fractions}}
    out = {"overall": one(pairs)}
    for c in CONTROLLER_TYPES:
        out[c] = one(pairs[pairs["controller_type"] == c])
    return out


def speed_bin(v: pd.Series, width: float, vmax: float) -> pd.Series:
    edges = np.arange(0.0, vmax + width, width)
    return pd.cut(v, edges, right=False, labels=[f"{a:g}-{a + width:g}" for a in edges[:-1]])


def gap_band(pairs: pd.DataFrame, bins: pd.Series, q: list[float], min_rows: int) -> dict:
    def one(df, b):
        g = df.groupby(b, observed=False)["gap"]
        tab = pd.DataFrame({"n": g.size(), f"q{q[0]:.2f}": g.quantile(q[0]),
                            f"q{q[1]:.2f}": g.quantile(q[1]), "median": g.median()})
        tab["sparse"] = tab["n"] < min_rows
        return {k: {kk: (None if pd.isna(vv) else (bool(vv) if kk == "sparse" else float(vv)))
                    for kk, vv in row.items()} for k, row in tab.iterrows() if row["n"] > 0}
    out = {"overall": one(pairs, bins)}
    for c in CONTROLLER_TYPES:
        m = pairs["controller_type"] == c
        out[c] = one(pairs[m], bins[m])
    return out


def near_equilibrium_mask(pairs: pd.DataFrame, dv_max: float, a_max: float, hold: int,
                          v_min: float = 0.0) -> np.ndarray:
    """True where v >= v_min, |dv| < dv_max and |a| < a_max hold for >= hold consecutive samples
    in a chunk."""
    cond = ((pairs["v"] >= v_min) & (pairs["dv"].abs() < dv_max)
            & (pairs["a"].abs() < a_max)).to_numpy()
    out = np.zeros(len(pairs), dtype=bool)
    # rows are stored in time order within each chunk
    for idx in pairs.groupby("chunk_id", observed=True).indices.values():
        idx = np.sort(idx)
        c = cond[idx]
        for s0, s1 in segments(c):
            if s1 - s0 >= hold:
                out[idx[s0:s1]] = True
    return out


def near_equilibrium(pairs: pd.DataFrame, bins: pd.Series, mask: np.ndarray) -> dict:
    def one(m_rows):
        g = pd.Series(mask[m_rows]).groupby(bins[m_rows].to_numpy(), observed=False)
        tab = pd.DataFrame({"n": g.size(), "share": g.mean()})
        return {"share_overall": float(mask[m_rows].mean()),
                "per_bin": {k: {"n": int(r["n"]), "share": float(r["share"])}
                            for k, r in tab.iterrows() if r["n"] > 0}}
    out = {"overall": one(np.ones(len(pairs), dtype=bool))}
    for c in CONTROLLER_TYPES:
        out[c] = one((pairs["controller_type"] == c).to_numpy())
    return out


def time_per_type(pairs: pd.DataFrame, drop_report: dict, dt: float, table4: dict) -> dict:
    raw = {c: 0 for c in CONTROLLER_TYPES}
    for rep in drop_report["files"].values():
        for p in rep["pairs"].values():
            raw[p["controller_type"]] += p["rows_total"]
    kept = pairs["controller_type"].astype(str).value_counts().to_dict()
    out = {}
    for c in CONTROLLER_TYPES:
        out[c] = {"raw_follower_hours": raw[c] * dt / 3600,
                  "pair_table_follower_hours": kept.get(c, 0) * dt / 3600,
                  "runs": int(pairs.loc[pairs["controller_type"] == c, "run_id"].nunique())}
    acc_raw = out["ACC-min"]["raw_follower_hours"] + out["ACC-max"]["raw_follower_hours"]
    out["table4_comparison"] = {
        "human": {"table4_h": table4["human"], "files_follower_h": out["human"]["raw_follower_hours"]},
        "ACC": {"table4_h": table4["ACC"], "files_follower_h": acc_raw,
                "files_h_incl_leader_in_all_runs": acc_raw + sum(
                    rep["pairs"]["position2"]["rows_total"] * dt / 3600
                    for rep in drop_report["files"].values())},
    }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-config", default="Configs/data.toml")
    ap.add_argument("--config", default="Configs/stats.toml")
    args = ap.parse_args(argv)
    dcfg, cfg = load_config(args.data_config), load_config(args.config)
    pairs = pd.read_parquet(resolve(dcfg["paths"]["pairs"]))
    pairs = pairs.sort_values(["chunk_id", "t"], kind="stable").reset_index(drop=True)
    drop_report = json.loads(resolve(dcfg["paths"]["drop_report"]).read_text())
    dt = dcfg["sampling"]["dt"]
    sb = cfg["speed_bins"]
    bins = speed_bin(pairs["v"], sb["width"], sb["max"])
    ne = cfg["near_equilibrium"]
    mask = near_equilibrium_mask(pairs, ne["dv_max"], ne["a_max"], int(round(ne["hold_s"] / dt)),
                                 ne["v_min"])
    gb = gap_band(pairs, bins, cfg["gap_band"]["quantiles"], sb["min_rows_per_bin"])
    from phantomjam.splits import all_split_counts
    stats = {
        "config": cfg,
        "speed_sd": speed_sd(pairs, cfg["noise"]["fractions_of_speed_sd"]),
        "time_per_type": time_per_type(pairs, drop_report, dt, cfg["reference"]["table4_hours"]),
        "gap_band": gb,
        "sparse_bins_excluded_from_margin_curves": {
            k: [b for b, r in v.items() if r["sparse"]] for k, v in gb.items()},
        "near_equilibrium": near_equilibrium(pairs, bins, mask),
        "split_counts": {k: v.to_dict() for k, v in all_split_counts(pairs).items()},
    }
    out = resolve(cfg["paths"]["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("speed_sd", "time_per_type")}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
