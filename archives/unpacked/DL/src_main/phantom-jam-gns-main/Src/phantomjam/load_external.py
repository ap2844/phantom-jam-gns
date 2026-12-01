"""Convert the external datasets (Configs/datasets.toml) to the openACC generic layout.

Each run is written to Data/processed/<name>/converted/<run>.csv: metadata rows (Date, Vehicle_order,
Number_of_vehicles, ACC, Distance_setting and dataset-specific keys), then Time, Speed<i>, IVS<i>
(gap between car i and car i+1, bumper to bumper), Driver<i> (Human / ACC / CACC), on a 0.1 s grid.
phantomjam.audit_campaign and phantomjam.load_campaign then read these files exactly as they read
the openACC campaigns (Configs/campaigns_external.toml). A conversion report goes to
Results/stats/<name>/conversion.json. No event, dip, D or label is computed here.

Usage:  python -m phantomjam.load_external --dataset uga_ev      (or --all)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve

R_EARTH = 6371000.0
HEADING_HALF = 10          # samples either side for the heading used to sign a GPS gap


# ---------------------------------------------------------------- helpers
def local_xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.deg2rad(lon - lon0) * R_EARTH * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * R_EARTH
    return x, y


def on_grid(k: np.ndarray, vals: dict, kg: np.ndarray) -> dict:
    """Place per-car samples (integer 0.1 s keys k) on the run grid kg; NaN where absent."""
    pos = np.searchsorted(kg, k)
    out = {}
    for name, v in vals.items():
        a = np.full(len(kg), np.nan)
        a[pos] = v
        out[name] = a
    return out


def upsample(k: np.ndarray, vals: dict, step: int) -> tuple[np.ndarray, dict]:
    """Linear interpolation from samples `step` keys apart to every key, only between consecutive
    samples exactly `step` apart (a longer gap stays missing)."""
    if step == 1:
        return k, vals
    seg_ok = np.diff(k) == step
    kk = [k[:1]]
    out = {n: [v[:1]] for n, v in vals.items()}
    for j in range(len(k) - 1):
        if seg_ok[j]:
            f = np.arange(1, step + 1) / step
            kk.append(k[j] + np.arange(1, step + 1))
            for n, v in vals.items():
                out[n].append(v[j] + f * (v[j + 1] - v[j]))
        else:
            kk.append(k[j + 1:j + 2])
            for n, v in vals.items():
                out[n].append(v[j + 1:j + 2])
    return np.concatenate(kk), {n: np.concatenate(v) for n, v in out.items()}


def signed_gap(xa, ya, xb, yb, length_a: float) -> np.ndarray:
    """Antenna distance between leader a and follower b, signed by projection on a's heading (from
    its positions HEADING_HALF samples either side), minus a's length."""
    n = len(xa)
    i0 = np.clip(np.arange(n) - HEADING_HALF, 0, n - 1)
    i1 = np.clip(np.arange(n) + HEADING_HALF, 0, n - 1)
    hx, hy = xa[i1] - xa[i0], ya[i1] - ya[i0]
    hn = np.hypot(hx, hy)
    d = np.hypot(xa - xb, ya - yb)
    proj = ((xa - xb) * hx + (ya - yb) * hy) / np.where(hn > 0, hn, np.nan)
    sign = np.where(np.isfinite(proj), np.sign(proj), np.nan)
    return sign * d - length_a


def write_generic(path: Path, date: str, order: list[str], acc_flag: str, setting: str,
                  extra_meta: dict, t: np.ndarray, speeds: dict, gaps: dict, drivers: dict,
                  extra_cols: dict | None = None) -> None:
    """openACC generic layout. speeds/drivers: {position: array}; gaps: {i: gap car i -> i+1}."""
    y, m, d = date.split("-")
    lines = [f"Date,{int(d)},{int(m)},{y}", "Vehicle_order," + ",".join(order),
             f"Number_of_vehicles,{len(order)}", f"ACC,{acc_flag}", f"Distance_setting,{setting}"]
    lines += [f"{k},{v}" for k, v in extra_meta.items()]
    cols = {"Time": np.round(t, 1)}
    for p in sorted(speeds):
        cols[f"Speed{p}"] = np.round(speeds[p], 4)
    for i in sorted(gaps):
        cols[f"IVS{i}"] = np.round(gaps[i], 3)
    for p in sorted(drivers):
        cols[f"Driver{p}"] = drivers[p]
    for k, v in (extra_cols or {}).items():
        cols[k] = np.round(v, 3)
    df = pd.DataFrame(cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
        df.to_csv(fh, index=False, float_format="%.4f", lineterminator="\n")


def gps_week_key(s: str) -> int:
    """CATS 'GPS time' 'WWWW:Dsssss.s' (week, day of week, seconds of day) -> 0.1 s key."""
    w, rest = s.split(":")
    return int(round((int(w) * 7 * 86400 + int(rest[0]) * 86400 + float(rest[1:])) * 10))


def gps_week_date(s: str) -> str:
    w, rest = s.split(":")
    day = pd.Timestamp("1980-01-06") + pd.Timedelta(days=int(w) * 7 + int(rest[0]))
    return day.strftime("%Y-%m-%d")


def read_sheet(path: Path, sheet: str, latlon_order: str) -> pd.DataFrame | None:
    """CATS sheet -> frame with k (0.1 s key), lat, lon, v. Rows without a time are dropped."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        return None
    rows = [r[:5] for r in wb[sheet].iter_rows(values_only=True)]
    rows = [r for r in rows if len(r) >= 5 and isinstance(r[1], str) and ":" in r[1]
            and r[4] is not None]
    if not rows:
        return None
    d = pd.DataFrame(rows, columns=["i", "gps", "c3", "c4", "v"])
    lat, lon = (d["c3"], d["c4"]) if latlon_order == "latlon" else (d["c4"], d["c3"])
    out = pd.DataFrame({"k": d["gps"].map(gps_week_key), "lat": lat.astype(float),
                        "lon": lon.astype(float), "v": d["v"].astype(float)})
    out.attrs["date"] = gps_week_date(d["gps"].iloc[0])
    return out


def assemble(cars: list[pd.DataFrame | None], step: int, lengths: list[float]) -> dict:
    """Common 0.1 s grid for one run. cars[i] has k, lat, lon, v (None = car absent)."""
    rep = {"duplicate_keys_dropped": {}, "samples": {}}
    present = [i for i, c in enumerate(cars) if c is not None and len(c)]
    up = {}
    for i in present:
        c = cars[i].sort_values("k")
        dup = c["k"].duplicated()
        rep["duplicate_keys_dropped"][i + 1] = int(dup.sum())
        c = c[~dup]
        k, vals = upsample(c["k"].to_numpy(), {n: c[n].to_numpy(float) for n in ("lat", "lon", "v")},
                           step)
        up[i] = (k, vals)
        rep["samples"][i + 1] = int(len(c))
    kmin = min(up[i][0].min() for i in up)
    kmax = max(up[i][0].max() for i in up)
    kg = np.arange(kmin, kmax + 1)
    lat0 = float(np.nanmean(cars[present[0]]["lat"]))
    lon0 = float(np.nanmean(cars[present[0]]["lon"]))
    g = {}
    for i, (k, vals) in up.items():
        gv = on_grid(k, vals, kg)
        x, y = local_xy(gv["lat"], gv["lon"], lat0, lon0)
        g[i] = {"v": gv["v"], "x": x, "y": y}
    speeds = {i + 1: g[i]["v"] for i in g}
    gaps = {}
    for i in g:
        if i + 1 in g:
            gaps[i + 1] = signed_gap(g[i]["x"], g[i]["y"], g[i + 1]["x"], g[i + 1]["y"], lengths[i])
    return {"t": (kg - kg[0]) / 10.0, "speeds": speeds, "gaps": gaps, "report": rep,
            "n_grid": int(len(kg))}


# ---------------------------------------------------------------- UGA EV platoon
def convert_uga(c: dict, cv: dict, out: Path) -> dict:
    raw = resolve(c["raw_dir"]) / "rawData"
    report = {}
    for e in range(1, 13):
        key = str(e)
        pedal, control, headway, rate = cv["experiments"][key]
        if e in cv["exclude_experiments"]:
            report[f"exp{e:02d}"] = {"excluded": "authors' exclusion (experiment)"}
            continue
        files = [raw / "LEADCAR" / f"leadingcar{e}.csv"] + [
            raw / f"FLWCAR{i}" / f"followingcar_{i}_{e}.csv" for i in (1, 2, 3)]
        drop = set(cv["exclude_cars"].get(key, []))
        cars, date = [], None
        for pos, f in enumerate(files, start=1):
            if pos in drop:
                cars.append(None)
                continue
            d = pd.read_csv(f)
            ts = pd.to_datetime(d["Time"], utc=True)
            date = date or ts.iloc[0].strftime("%Y-%m-%d")
            k = np.rint((ts - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds().to_numpy()
                        * 10).astype(np.int64)
            cars.append(pd.DataFrame({"k": k, "lat": d["Latitude"], "lon": d["Longitude"],
                                      "v": d["Speed"] / 3.6}))
        a = assemble(cars, 1, cv["lengths_m"])
        drv = "ACC" if control == "ACC" else "Human"
        drivers = {p: np.full(a["n_grid"], "Human" if p == 1 else drv, dtype=object)
                   for p in a["speeds"]}
        order = [v for p, v in enumerate(cv["vehicles"], start=1) if p not in drop]
        name = f"exp{e:02d}"
        write_generic(out / f"{name}.csv", date, order, "1" if control == "ACC" else "0",
                      headway if control == "ACC" else "none",
                      {"Pedal_mode": pedal, "Control_mode": control, "Adaptation_rate": rate,
                       "Excluded_cars": "/".join(map(str, sorted(drop))) or "none",
                       "Gap_source": "GPS antenna distance minus leader length"},
                      a["t"], a["speeds"], a["gaps"], drivers)
        report[name] = {"date": date, "cars": sorted(a["speeds"]), "excluded_cars": sorted(drop),
                        "duration_s": a["n_grid"] / 10, **a["report"]}
    return report


# ---------------------------------------------------------------- CATS
def _tests(sheet: str) -> list[int]:
    a = [int(x) for x in re.findall(r"\d+", sheet)]
    return list(range(a[0], a[-1] + 1))


def headway_of(tests: list[int], table: dict) -> int | None:
    hs = {int(h) for h, (lo, hi) in table.items() for t in tests if lo <= t <= hi}
    return hs.pop() if len(hs) == 1 else None


def convert_cats_acc(c: dict, cv: dict, out: Path) -> dict:
    import openpyxl
    raw = resolve(c["raw_dir"])
    report = {}
    for day in ("test1118", "test1124"):
        files = sorted((raw / day).glob("test*.xlsx"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        for f in files:
            cars = [read_sheet(f, f"veh {i}", "lonlat") for i in range(1, 6)]
            a = assemble(cars, 1, [cv["length_m"]] * 5)
            date = next(x.attrs["date"] for x in cars if x is not None)
            drivers = {p: np.full(a["n_grid"], cv["five_car_types"][p - 1], dtype=object)
                       for p in a["speeds"]}
            name = f"{day}_{f.stem}"
            write_generic(out / f"{name}.csv", date, [f"veh{i}" for i in range(1, 6)], "2",
                          cv["five_car_setting"],
                          {"Gap_source": "GPS antenna distance minus nominal length",
                           "Missing_cars": "/".join(str(i + 1) for i, x in enumerate(cars)
                                                    if x is None) or "none"},
                          a["t"], a["speeds"], a["gaps"], drivers)
            report[name] = {"date": date, "cars": sorted(a["speeds"]),
                            "missing_cars": [i + 1 for i, x in enumerate(cars) if x is None],
                            "duration_s": a["n_grid"] / 10, "raw_step_s": 0.1, **a["report"]}
    lead, foll = raw / "test0501" / "Leading vehicle.xlsx", raw / "test0501" / "Following vehicle.xlsx"
    for sheet in openpyxl.load_workbook(lead, read_only=True).sheetnames:
        cars = [read_sheet(lead, sheet, "latlon"), read_sheet(foll, sheet, "latlon")]
        a = assemble(cars, 10, [cv["length_m"]] * 2)
        hw = headway_of(_tests(sheet), cv["test0501_headway"])
        setting = cv["headway_setting_map"][str(hw)] if hw else "unknown"
        drivers = {1: np.full(a["n_grid"], "Human", dtype=object),
                   2: np.full(a["n_grid"], "ACC", dtype=object)}
        name = f"test0501_{sheet}"
        date = cars[0].attrs["date"]
        write_generic(out / f"{name}.csv", date, ["Leading", "Following"], "1", setting,
                      {"Headway_setting": hw, "Tests": sheet, "Raw_rate_hz": 1,
                       "Gap_source": "GPS antenna distance minus nominal length"},
                      a["t"], a["speeds"], a["gaps"], drivers)
        report[name] = {"date": date, "cars": sorted(a["speeds"]), "headway": hw,
                        "duration_s": a["n_grid"] / 10, "raw_step_s": 1.0, **a["report"]}
    return report


def convert_cats_platoon(c: dict, cv: dict, out: Path) -> dict:
    import openpyxl
    raw = resolve(c["raw_dir"]) / "Platoon raw data"
    files = [raw / f for f in cv["files"]]
    sheets = []
    for f in files:
        for s in openpyxl.load_workbook(f, read_only=True).sheetnames:
            if s not in sheets:
                sheets.append(s)
    report = {}
    for sheet in sheets:
        cars = [read_sheet(f, sheet, "latlon") for f in files]
        name = f"platoon_{sheet}"
        if cars[0] is None:
            report[name] = {"excluded": "no platoon-leader (Leading) file for this sheet",
                            "cars_present": [i + 1 for i, x in enumerate(cars) if x is not None]}
            continue
        a = assemble(cars, 10, [cv["length_m"]] * 3)
        hw = headway_of(_tests(sheet), cv["headway_by_test"])
        drivers = {p: np.full(a["n_grid"], cv["types"][p - 1], dtype=object) for p in a["speeds"]}
        date = cars[0].attrs["date"]
        write_generic(out / f"{name}.csv", date, ["Leading", "Black-Mid", "Red-Last"], "1",
                      cv["setting"] if hw == 1 else "unknown",
                      {"Headway_setting": hw, "Tests": sheet, "Raw_rate_hz": 1,
                       "Missing_cars": "/".join(str(i + 1) for i, x in enumerate(cars)
                                                if x is None) or "none",
                       "Gap_source": "GPS antenna distance minus nominal length"},
                      a["t"], a["speeds"], a["gaps"], drivers)
        report[name] = {"date": date, "cars": sorted(a["speeds"]), "headway": hw,
                        "missing_cars": [i + 1 for i, x in enumerate(cars) if x is None],
                        "duration_s": a["n_grid"] / 10, "raw_step_s": 1.0, **a["report"]}
    return report


# ---------------------------------------------------------------- CARMA1 (FHWA CACC proof of concept)
def fill_short(a: np.ndarray, max_n: int) -> tuple[np.ndarray, int]:
    """Linear interpolation over runs of at most max_n missing samples between two present ones."""
    a = a.copy()
    m = np.isnan(a)
    if not m.any():
        return a, 0
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    filled = 0
    for s0, s1 in zip(starts, ends):
        if s0 == 0 or s1 == len(a) or s1 - s0 > max_n:
            continue
        a[s0:s1] = np.interp(np.arange(s0, s1), [s0 - 1, s1], [a[s0 - 1], a[s1]])
        filled += s1 - s0
    return a, filled


def convert_carma(c: dict, cv: dict, out: Path) -> dict:
    raw = resolve(c["raw_dir"]) / "runs"
    report = {}
    starts = {}
    for f in sorted(raw.glob("run*.csv")):
        d = pd.read_csv(f, usecols=["bin_utc_time_formatted", "elapsed_time_s"])
        if len(d) < 10:
            continue
        d = d.sort_values("elapsed_time_s")
        ts = pd.to_datetime(d["bin_utc_time_formatted"].iloc[0], format="%m/%d/%Y %H:%M:%S.%f")
        starts[ts.strftime("%Y%m%d %H%M")] = f
    for r in cv["runs"]:
        f = starts.get(r["title"])
        name = f"run_{r['title'].replace(' ', '_')}"
        if f is None:
            report[name] = {"excluded": "no dataset run starts at this title's minute"}
            continue
        d = pd.read_csv(f).sort_values("elapsed_time_s").drop_duplicates("elapsed_time_s")
        k20 = np.rint(d["elapsed_time_s"].to_numpy() * 20).astype(np.int64)
        d = d[k20 % 2 == 0]
        k = (np.rint(d["elapsed_time_s"].to_numpy() * 10)).astype(np.int64)
        kg = np.arange(k.min(), k.max() + 1)
        pos = np.searchsorted(kg, k)
        def col(name):
            a = np.full(len(kg), np.nan)
            a[pos] = pd.to_numeric(d[name.lower()], errors="coerce").to_numpy(float)
            return a
        sfx = [cv["suffix"][v] for v in r["order"]]
        speeds, gaps, rep = {}, {}, {"run_file": f.name, "filled_samples": {}}
        for p, s in enumerate(sfx, start=1):
            src = cv["speed"] if not (r["order"][p - 1] == "WHITE" and r["mode"] in ("ACC", "Hybrid")) \
                else cv["speed_white_acc"]
            v, nf = fill_short(col(f"{src}_{s}"), cv["max_fill_samples"])
            speeds[p] = v
            rep["filled_samples"][f"Speed{p}"] = nf
            rep[f"speed_source_{p}"] = src
            if p >= 2:
                g = col(f"{cv['gap']}_{s}")
                rep.setdefault("radar_zero_samples", {})[f"IVS{p - 1}"] = int((g <= 0).sum())
                g[g <= 0] = np.nan                   # range 0: no radar target (sentinel), missing
                g, nf = fill_short(g, cv["max_fill_samples"])
                gaps[p - 1] = g
                rep["filled_samples"][f"IVS{p - 1}"] = nf
        n = len(kg)
        drv = "CACC" if r["mode"] == "CACC" else "ACC"
        drivers = {p: np.full(n, "ACC" if p == 1 else drv, dtype=object) for p in speeds}
        date = f"{r['title'][:4]}-{r['title'][4:6]}-{r['title'][6:8]}"
        write_generic(out / f"{name}.csv", date, r["order"], "1", "min",
                      {"Mode": r["mode"], "Scenario": r["scenario"], "Source_run": f.stem,
                       "Gap_source": f"{cv['gap']} (follower radar)",
                       "Time_gap_setting_s": 1.2 if r["mode"] == "CACC" else 1.1},
                      (kg - kg[0]) / 10.0, speeds, gaps, drivers)
        report[name] = {"date": date, "mode": r["mode"], "scenario": r["scenario"],
                        "order": r["order"], "duration_s": n / 10, "raw_step_s": 0.05, **rep}
    return report


CONVERTERS = {"uga_ev": convert_uga, "cats_acc": convert_cats_acc,
              "cats_platoon": convert_cats_platoon, "carma1": convert_carma}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--config", default="Configs/datasets.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    names = list(CONVERTERS) if args.all else args.dataset
    for name in names:
        out = resolve(f"Data/processed/{name}/converted")
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.csv"):
            old.unlink()
        rep = CONVERTERS[name](cfg["dataset"][name], cfg["convert"][name], out)
        rp = resolve(f"Results/stats/{name}/conversion.json")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, indent=1, default=str))
        print(f"{name}: {sum('excluded' not in r for r in rep.values())} runs converted, "
              f"{sum('excluded' in r for r in rep.values())} excluded -> {out}")


if __name__ == "__main__":
    main()
