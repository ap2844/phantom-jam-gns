"""Build the follower pair table from the openACC AstaZero platoon files.

One row per follower per 0.1 s. Rules (Gorodnichev and Moseva, cf-stability):
- IVS column i is the gap of follower i+1 (behind car i).
- Keep gaps in [gap.min, gap.max].
- Leader position comes from integrating leader speed; follower position = leader position - gap.
- Acceleration from an 11-sample Savitzky-Golay derivative of follower speed.
- Drop samples where the gap rate s-dot and dv = v_lead - v differ by more than 0.2 m/s
  (absolute reading; the relative reading is kept in the config for reference).
- Contiguous kept segments shorter than chunks.min_fragment_s are dropped; the rest are cut into
  chunks of chunks.length_s.

Usage:  python -m phantomjam.load_openacc --config Configs/data.toml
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

N_META_ROWS = 5
EXPECTED_COLUMNS = (
    ["Time"]
    + [f"{q}{i}" for i in range(1, 6) for q in ("Speed", "Lat", "Lon", "Alt", "E", "N", "U")]
    + [f"Driver{i}" for i in range(1, 6)]
    + [f"IVS{i}" for i in range(1, 5)]
)
PAIR_COLUMNS = [
    "run_id", "file", "date", "position", "follower_vehicle", "leader_vehicle", "controller_type",
    "t", "v_lead", "v", "gap", "dv", "a", "x_lead", "x", "chunk_id",
]
CONTROLLER_TYPES = ("human", "ACC-min", "ACC-max")


# ---------------------------------------------------------------- metadata and raw reading
def read_metadata(path: str | Path) -> dict:
    """Parse the five metadata rows at the top of a platoon CSV."""
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for _ in range(N_META_ROWS):
            fields = [x.strip() for x in fh.readline().rstrip("\r\n").split(",")]
            rows[fields[0]] = [x for x in fields[1:] if x != ""]
    expected = {"Date", "Vehicle_order", "Number_of_vehicles", "ACC", "Distance_setting"}
    if set(rows) != expected:
        raise ValueError(f"{path}: unexpected metadata keys {sorted(rows)}")
    day, month, year = (int(x) for x in rows["Date"][:3])
    meta = {
        "date": f"{year:04d}-{month:02d}-{day:02d}",
        "vehicle_order": rows["Vehicle_order"],
        "n_vehicles": int(rows["Number_of_vehicles"][0]),
        "acc": int(rows["ACC"][0]),
        "distance_setting": rows["Distance_setting"][0].lower(),
    }
    if len(meta["vehicle_order"]) != meta["n_vehicles"]:
        raise ValueError(f"{path}: Vehicle_order has {len(meta['vehicle_order'])} entries, "
                         f"Number_of_vehicles = {meta['n_vehicles']}")
    return meta


def read_platoon(path: str | Path) -> tuple[dict, pd.DataFrame]:
    """Return (metadata, data frame) for one platoon file, checking the column layout."""
    meta = read_metadata(path)
    df = pd.read_csv(path, skiprows=N_META_ROWS)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"{path}: column names differ from the expected 45-column layout")
    if df.drop(columns=[f"Driver{i}" for i in range(1, 6)]).isna().any().any():
        raise ValueError(f"{path}: NaNs in numeric columns")
    df["Time"] = df["Time"].round(1)
    dt = np.diff(df["Time"].to_numpy())
    if not np.allclose(dt, 0.1, atol=1e-6):
        raise ValueError(f"{path}: irregular time step")
    return meta, df


def run_id_from_file(path: str | Path, meta: dict) -> str:
    m = re.search(r"platoon(\d+)", Path(path).stem)
    if not m:
        raise ValueError(f"cannot read platoon number from {path}")
    return f"{meta['date']}_platoon{int(m.group(1))}"


def controller_type(driver: str, meta: dict) -> str:
    """Map a follower's Driver value plus file metadata to human / ACC-min / ACC-max."""
    driver = driver.strip()
    if driver == "Human":
        if meta["acc"] != 0:
            raise ValueError("Driver column says Human but metadata ACC = 1")
        return "human"
    if driver == "ACC":
        if meta["acc"] != 1:
            raise ValueError("Driver column says ACC for a follower but metadata ACC = 0")
        setting = meta["distance_setting"]
        if setting not in ("min", "max"):
            raise ValueError(f"ACC follower with distance setting {setting!r}")
        return f"ACC-{setting}"
    raise ValueError(f"unknown Driver value {driver!r}")


# ---------------------------------------------------------------- filters
def gap_rate(gap: np.ndarray, dt: float, method: str, window: int, polyorder: int) -> np.ndarray:
    if method == "savgol":
        return savgol_filter(gap, window, polyorder, deriv=1, delta=dt)
    if method == "diff":
        return np.gradient(gap, dt)
    raise ValueError(f"unknown sdot method {method!r}")


def inconsistent(sdot: np.ndarray, dv: np.ndarray, mode: str, threshold: float,
                 dv_floor: float | None = None) -> np.ndarray:
    """True where the gap rate and the speed difference disagree.

    absolute: |sdot - dv| > threshold (m/s). relative: |sdot - dv| > threshold * max(|dv|, dv_floor).
    """
    err = np.abs(sdot - dv)
    if mode == "relative":
        if dv_floor is None:
            raise ValueError("relative reading needs dv_floor ([consistency.relative_reference])")
        return err > threshold * np.maximum(np.abs(dv), dv_floor)
    if mode == "absolute":
        return err > threshold
    raise ValueError(f"unknown consistency mode {mode!r}")


def _dv_floor(cc: dict) -> float | None:
    return cc.get("relative_reference", {}).get("dv_floor")


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges [start, end) of contiguous True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def chunk_labels(n: int, length: int, tail: str) -> np.ndarray:
    """Chunk index per sample for a segment of n samples (-1 = dropped tail)."""
    k = n // length
    if k == 0:
        return np.zeros(n, dtype=int)  # only reachable when min_fragment_s < length_s
    lab = np.minimum(np.arange(n) // length, k - 1 if tail == "merge" else k)
    if tail == "drop":
        lab[k * length:] = -1
    elif tail != "merge":
        raise ValueError(f"unknown tail option {tail!r}")
    return lab


# ---------------------------------------------------------------- pair table
def build_file(path: str | Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Pair rows and a drop report for one file."""
    meta, df = read_platoon(path)
    run_id = run_id_from_file(path, meta)
    dt = cfg["sampling"]["dt"]
    sg = cfg["savgol"]
    cc = cfg["consistency"]
    ch = cfg["chunks"]
    L = int(round(ch["length_s"] / dt))
    min_frag = int(round(ch["min_fragment_s"] / dt))
    t = df["Time"].to_numpy()

    frames, rep_pairs = [], {}
    for pos in range(2, 6):
        drivers = df[f"Driver{pos}"].unique()
        if len(drivers) != 1:
            raise ValueError(f"{path}: Driver{pos} changes within the file: {drivers}")
        ctype = controller_type(drivers[0], meta)
        v_lead = df[f"Speed{pos - 1}"].to_numpy()
        v = df[f"Speed{pos}"].to_numpy()
        gap = df[f"IVS{pos - 1}"].to_numpy()
        dv = v_lead - v
        a = savgol_filter(v, sg["window"], sg["polyorder"], deriv=1, delta=dt)
        x_lead = cumulative_trapezoid(v_lead, dx=dt, initial=0.0)

        ok_gap = (gap >= cfg["gap"]["min"]) & (gap <= cfg["gap"]["max"])
        sdot = gap_rate(gap, dt, cc["sdot"], sg["window"], sg["polyorder"])
        bad_cons = inconsistent(sdot, dv, cc["mode"], cc["threshold"], _dv_floor(cc))
        keep = ok_gap & ~bad_cons

        chunk = np.full(len(t), -1, dtype=int)
        n_short, short_samples, n_seg, tail_samples, next_chunk = 0, 0, 0, 0, 0
        for s0, s1 in segments(keep):
            n = s1 - s0
            if n < min_frag:
                n_short += 1
                short_samples += n
                continue
            n_seg += 1
            lab = chunk_labels(n, L, ch["tail"])
            tail_samples += int((lab < 0).sum())
            lab = np.where(lab >= 0, lab + next_chunk, -1)
            next_chunk = lab.max() + 1
            chunk[s0:s1] = lab
        kept = chunk >= 0

        rep_pairs[f"position{pos}"] = {
            "controller_type": ctype,
            "rows_total": int(len(t)),
            "dropped_gap_range": int((~ok_gap).sum()),
            "dropped_consistency": int((ok_gap & bad_cons).sum()),
            "dropped_short_fragment": int(short_samples),
            "dropped_chunk_tail": int(tail_samples),
            "rows_kept": int(kept.sum()),
            "segments_kept": int(n_seg),
            "short_fragments": int(n_short),
            "short_fragment_time_s": round(short_samples * dt, 1),
        }
        idx = np.flatnonzero(kept)
        frames.append(pd.DataFrame({
            "run_id": run_id,
            "file": Path(path).name,
            "date": meta["date"],
            "position": np.int8(pos),
            "follower_vehicle": meta["vehicle_order"][pos - 1],
            "leader_vehicle": meta["vehicle_order"][pos - 2],
            "controller_type": ctype,
            "t": t[idx],
            "v_lead": v_lead[idx],
            "v": v[idx],
            "gap": gap[idx],
            "dv": dv[idx],
            "a": a[idx],
            "x_lead": x_lead[idx],
            "x": x_lead[idx] - gap[idx],
            "chunk_id": [f"{run_id}_p{pos}_c{c:03d}" for c in chunk[idx]],
        }))
    report = {"run_id": run_id, "meta": meta, "pairs": rep_pairs}
    return pd.concat(frames, ignore_index=True)[PAIR_COLUMNS], report


def platoon_files(raw_dir: str | Path) -> list[Path]:
    files = sorted(Path(raw_dir).glob("ASta_*_platoon*.csv"),
                   key=lambda p: (p.stem.split("_")[1][2:4] + p.stem.split("_")[1][:2],
                                  int(re.search(r"platoon(\d+)", p.stem).group(1))))
    if not files:
        raise FileNotFoundError(f"no platoon files in {raw_dir}")
    return files


def build_pairs(cfg: dict) -> tuple[pd.DataFrame, dict]:
    frames, reports = [], {}
    for f in platoon_files(resolve(cfg["paths"]["raw_dir"])):
        df, rep = build_file(f, cfg)
        frames.append(df)
        reports[f.name] = rep
    pairs = pd.concat(frames, ignore_index=True)
    for c in ("run_id", "file", "date", "follower_vehicle", "leader_vehicle", "controller_type"):
        pairs[c] = pairs[c].astype("category")
    return pairs, reports


def consistency_variants(cfg: dict) -> dict:
    """Share of gap-valid samples dropped by the consistency rule under four readings, per file."""
    dt, sg, cc = cfg["sampling"]["dt"], cfg["savgol"], cfg["consistency"]
    out = {}
    for f in platoon_files(resolve(cfg["paths"]["raw_dir"])):
        _, df = read_platoon(f)
        tallies = {}
        n_valid = 0
        for pos in range(2, 6):
            gap = df[f"IVS{pos - 1}"].to_numpy()
            dv = (df[f"Speed{pos - 1}"] - df[f"Speed{pos}"]).to_numpy()
            ok = (gap >= cfg["gap"]["min"]) & (gap <= cfg["gap"]["max"])
            n_valid += int(ok.sum())
            for method in ("savgol", "diff"):
                sdot = gap_rate(gap, dt, method, sg["window"], sg["polyorder"])
                for mode in ("relative", "absolute"):
                    bad = inconsistent(sdot, dv, mode, cc["threshold"], _dv_floor(cc))
                    key = f"{method}_{mode}"
                    tallies[key] = tallies.get(key, 0) + int((ok & bad).sum())
        out[f.name] = {k: v / n_valid for k, v in tallies.items()}
    return out


def summarise_reports(reports: dict) -> pd.DataFrame:
    rows = []
    for fname, rep in reports.items():
        for pos, r in rep["pairs"].items():
            rows.append({"file": fname, "position": pos, **r})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="Configs/data.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    pairs, reports = build_pairs(cfg)
    out = resolve(cfg["paths"]["pairs"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(out, index=False)
    report = {"config": cfg, "files": reports, "consistency_variants": consistency_variants(cfg)}
    rp = resolve(cfg["paths"]["drop_report"])
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=1))
    s = summarise_reports(reports)
    cols = ["rows_total", "dropped_gap_range", "dropped_consistency", "dropped_short_fragment",
            "dropped_chunk_tail", "rows_kept", "short_fragments"]
    print(s.groupby("file", sort=False)[cols].sum().to_string())
    print(f"\n{len(pairs):,} pair rows, {pairs['chunk_id'].nunique():,} chunks -> {out}")


if __name__ == "__main__":
    main()
