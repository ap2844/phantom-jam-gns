"""Pair tables for the other openACC campaigns, with the AstaZero rules.

The AstaZero files share one fixed 45-column layout and have their own strict parser
(phantomjam.load_openacc). The other campaigns differ: columns vary per file, cars can be missing,
values can be blank, the Driver column can change within a file or be absent, and parts of a trip
were cut out. This module reads that general layout and applies the same rules as AstaZero
(Configs/data.toml): gap in [0.5, 120] m, |s-dot - dv| <= 0.2 m/s with the 11-sample
Savitzky-Golay s-dot, contiguous kept segments of at least 60 s, 60 s chunks with the tail merged.
One rule is added because these files need it: a sample with a missing speed or gap is dropped
(counted first), and a time step other than 0.1 s breaks the series.

Usage:  python -m phantomjam.load_campaign --campaign vicolungo   (or --all)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter

from phantomjam.config import load_config, resolve
from phantomjam.load_openacc import PAIR_COLUMNS, chunk_labels, inconsistent, segments

META_KEYS = ("Date", "Vehicle_order", "Number_of_vehicles", "ACC", "Distance_setting")


# ---------------------------------------------------------------- reading
def read_generic(path: str | Path) -> tuple[dict, pd.DataFrame]:
    """Metadata rows (everything before the 'Time,' header) and the data frame."""
    meta_rows: dict[str, list[str]] = {}
    n_meta = 0
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if line.startswith("Time,"):
                break
            fields = [x.strip() for x in line.rstrip("\r\n").split(",")]
            meta_rows[fields[0]] = [x for x in fields[1:] if x != ""]
            n_meta += 1
    df = pd.read_csv(path, skiprows=n_meta, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    date = meta_rows.get("Date", [])
    meta = {
        "date": (f"{int(date[2]):04d}-{int(date[1]):02d}-{int(date[0]):02d}" if len(date) >= 3
                 else None),
        "vehicle_order": meta_rows.get("Vehicle_order", []),
        "n_vehicles": int(meta_rows["Number_of_vehicles"][0]) if meta_rows.get(
            "Number_of_vehicles") else None,
        "acc": (meta_rows.get("ACC") or [None])[0],
        "distance_setting": (meta_rows.get("Distance_setting") or [None])[0],
        "other_keys": sorted(set(meta_rows) - set(META_KEYS)),
    }
    for c in df.columns:
        if not c.startswith("Driver"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Time"] = df["Time"].round(1)
    return meta, df


def car_columns(df: pd.DataFrame) -> dict:
    """Which per-car columns exist: {'speed': [i...], 'ivs': [i...], 'driver': [i...]}."""
    out = {}
    for key, pat in (("speed", r"Speed(\d+)$"), ("ivs", r"IVS(\d+)$"), ("driver", r"Driver(\d+)$")):
        out[key] = sorted(int(m.group(1)) for c in df.columns if (m := re.match(pat, c)))
    return out


def direct_pairs(cols: dict) -> list[int]:
    """Follower positions p with Speed{p-1}, Speed{p} and IVS{p-1} all present."""
    return [p for p in cols["speed"] if p >= 2 and p - 1 in cols["speed"] and p - 1 in cols["ivs"]]


def regular_stretches(t: np.ndarray, ok: np.ndarray, dt: float) -> list[tuple[int, int]]:
    """Half-open index ranges where ok holds and consecutive times differ by dt."""
    step_ok = np.concatenate([[False], np.abs(np.diff(t) - dt) < 1e-6])
    out = []
    for s0, s1 in segments(ok):
        cut = [s0] + [k for k in range(s0 + 1, s1) if not step_ok[k]] + [s1]
        out += [(a, b) for a, b in zip(cut[:-1], cut[1:]) if b > a]
    return out


# ---------------------------------------------------------------- controller type
def setting_of(meta: dict, vehicle: str, file_stem: str, ccfg: dict) -> str | None:
    raw = (meta["distance_setting"] or "").strip()
    smap = ccfg.get("setting_map", {})
    if raw in ccfg.get("mixed_settings", []):
        long_list = ccfg.get("_long_vehicles", {}).get(file_stem, [])
        return smap["long"] if vehicle in long_list else smap["short"]
    return smap.get(raw)


def controller_types(df: pd.DataFrame, pos: int, meta: dict, vehicle: str, file_stem: str,
                     ccfg: dict) -> np.ndarray:
    """Controller type per sample for the follower at `pos`: human, ACC-<setting> or unknown."""
    setting = setting_of(meta, vehicle, file_stem, ccfg)
    acc_type = f"ACC-{setting}" if setting else "ACC-unknown"
    col = f"Driver{pos}"
    n = len(df)
    if col in df.columns:
        d = df[col].astype(str).str.strip()
        out = np.full(n, "unknown", dtype=object)
        out[d.eq("Human").to_numpy()] = "human"
        out[d.eq("ACC").to_numpy()] = acc_type
        out[d.eq("CACC").to_numpy()] = "CACC"          # external datasets only (CARMA1); never ACC
        return out
    flag = (meta["acc"] or "").strip()
    if flag == "1":
        return np.full(n, acc_type, dtype=object)
    if flag == "0":
        return np.full(n, "human", dtype=object)
    return np.full(n, "unknown", dtype=object)


# ---------------------------------------------------------------- pair table
def build_file(path: Path, cfg: dict, ccfg: dict, campaign: str) -> tuple[pd.DataFrame, dict]:
    meta, df = read_generic(path)
    stem = path.stem
    run_id = f"{meta['date']}_{stem}"
    dt = cfg["sampling"]["dt"]
    sg, cc, ch = cfg["savgol"], cfg["consistency"], cfg["chunks"]
    if "consistency_threshold" in ccfg:        # external datasets (amendment 3, A10) only
        cc = {**cc, "threshold": ccfg["consistency_threshold"]}
    L = int(round(ch["length_s"] / dt))
    min_frag = int(round(ch["min_fragment_s"] / dt))
    t = df["Time"].to_numpy()
    cols = car_columns(df)
    order = meta["vehicle_order"]
    frames, rep = [], {}
    for pos in direct_pairs(cols):
        v_lead = df[f"Speed{pos - 1}"].to_numpy(float)
        v = df[f"Speed{pos}"].to_numpy(float)
        gap = df[f"IVS{pos - 1}"].to_numpy(float)
        ctype = controller_types(df, pos, meta, order[pos - 1] if pos - 1 < len(order) else "?",
                                 stem, ccfg)
        present = np.isfinite(v_lead) & np.isfinite(v) & np.isfinite(gap)
        dv = v_lead - v
        a = np.full(len(t), np.nan)
        sdot = np.full(len(t), np.nan)
        x_lead = np.full(len(t), np.nan)
        computable = np.zeros(len(t), dtype=bool)
        for s0, s1 in regular_stretches(t, present, dt):
            if s1 - s0 < sg["window"]:
                continue
            computable[s0:s1] = True
            a[s0:s1] = savgol_filter(v[s0:s1], sg["window"], sg["polyorder"], deriv=1, delta=dt)
            sdot[s0:s1] = savgol_filter(gap[s0:s1], sg["window"], sg["polyorder"], deriv=1,
                                        delta=dt)
            x_lead[s0:s1] = cumulative_trapezoid(v_lead[s0:s1], dx=dt, initial=0.0)
        ok_gap = (gap >= cfg["gap"]["min"]) & (gap <= cfg["gap"]["max"])
        bad_cons = np.zeros(len(t), dtype=bool)
        bad_cons[computable] = inconsistent(sdot[computable], dv[computable], cc["mode"],
                                            cc["threshold"])
        drop_missing = ~computable
        drop_gap = computable & ~ok_gap
        drop_cons = computable & ok_gap & bad_cons
        keep = computable & ok_gap & ~bad_cons
        chunk = np.full(len(t), -1, dtype=int)
        n_short = short_samples = tail_samples = next_chunk = 0
        for s0, s1 in regular_stretches(t, keep, dt):
            n = s1 - s0
            if n < min_frag:
                n_short += 1
                short_samples += n
                continue
            lab = chunk_labels(n, L, ch["tail"])
            tail_samples += int((lab < 0).sum())
            lab = np.where(lab >= 0, lab + next_chunk, -1)
            next_chunk = lab.max() + 1
            chunk[s0:s1] = lab
        kept = chunk >= 0
        types_kept = pd.Series(ctype[kept]).value_counts().to_dict()
        rep[f"position{pos}"] = {
            "follower_vehicle": order[pos - 1] if pos - 1 < len(order) else None,
            "leader_vehicle": order[pos - 2] if pos - 2 < len(order) else None,
            "rows_total": int(len(t)),
            "dropped_missing": int(drop_missing.sum()),
            "dropped_gap_range": int(drop_gap.sum()),
            "dropped_consistency": int(drop_cons.sum()),
            "dropped_short_fragment": int(short_samples),
            "dropped_chunk_tail": int(tail_samples),
            "rows_kept": int(kept.sum()),
            "short_fragments": int(n_short),
            "rows_kept_per_type": {k: int(v_) for k, v_ in types_kept.items()},
        }
        idx = np.flatnonzero(kept)
        if idx.size == 0:
            continue
        frames.append(pd.DataFrame({
            "run_id": run_id, "file": path.name, "date": meta["date"], "position": np.int8(pos),
            "follower_vehicle": rep[f"position{pos}"]["follower_vehicle"],
            "leader_vehicle": rep[f"position{pos}"]["leader_vehicle"],
            "controller_type": ctype[idx], "t": t[idx], "v_lead": v_lead[idx], "v": v[idx],
            "gap": gap[idx], "dv": dv[idx], "a": a[idx], "x_lead": x_lead[idx],
            "x": x_lead[idx] - gap[idx],
            "chunk_id": [f"{run_id}_p{pos}_c{c:03d}" for c in chunk[idx]],
        }))
    report = {"run_id": run_id, "meta": meta, "columns": cols, "direct_pairs": direct_pairs(cols),
              "pairs": rep}
    out = (pd.concat(frames, ignore_index=True)[PAIR_COLUMNS] if frames
           else pd.DataFrame(columns=PAIR_COLUMNS))
    out.insert(0, "campaign", campaign)
    return out, report


def campaign_files(ccfg: dict) -> list[Path]:
    raw = resolve(ccfg["raw_dir"])
    skip = set(ccfg.get("non_data_files", []))
    files = sorted((p for p in raw.glob("*.csv") if p.name not in skip),
                   key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.stem)])
    if not files:
        raise FileNotFoundError(f"no data files in {raw}")
    return files


def long_setting_vehicles(ccfg: dict) -> dict:
    """{file stem: [vehicles with the long setting]} for campaigns with mixed settings."""
    f = ccfg.get("long_setting_file")
    if not f:
        return {}
    tab = pd.read_csv(resolve(ccfg["raw_dir"]) / f)
    return {str(r.iloc[0]).strip(): [x.strip() for x in str(r.iloc[1]).split("/")]
            for _, r in tab.iterrows()}


def build_campaign(name: str, cfg: dict, campaigns: dict) -> tuple[pd.DataFrame, dict]:
    ccfg = dict(campaigns[name])
    ccfg["_long_vehicles"] = long_setting_vehicles(ccfg)
    frames, reports = [], {}
    for f in campaign_files(ccfg):
        df, rep = build_file(f, cfg, ccfg, name)
        frames.append(df)
        reports[f.name] = rep
    kept = [f for f in frames if len(f)]
    pairs = pd.concat(kept, ignore_index=True) if kept else frames[0].iloc[:0].copy()
    for c in ("campaign", "run_id", "file", "date", "follower_vehicle", "leader_vehicle",
              "controller_type"):
        pairs[c] = pairs[c].astype("category")
    pairs["position"] = pairs["position"].astype("int8")
    return pairs, reports


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data-config", default="Configs/data.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.data_config)
    camps = load_config(args.campaigns)["campaign"]
    names = [n for n, c in camps.items() if c.get("loader") == "generic"] if args.all else args.campaign
    for name in names:
        pairs, reports = build_campaign(name, cfg, camps)
        out = resolve(camps[name]["pairs"])
        out.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(out, index=False)
        rp = resolve(camps[name]["drop_report"])
        rp.parent.mkdir(parents=True, exist_ok=True)
        rules = {k: cfg[k] for k in ("sampling", "gap", "savgol", "consistency", "chunks")}
        if "consistency_threshold" in camps[name]:
            rules["consistency"] = {**rules["consistency"],
                                    "threshold": camps[name]["consistency_threshold"]}
        rp.write_text(json.dumps({"campaign": name, "rules": rules, "files": reports}, indent=1))
        print(f"{name}: {len(pairs):,} pair rows, {pairs['chunk_id'].nunique():,} chunks -> {out}")


if __name__ == "__main__":
    main()
