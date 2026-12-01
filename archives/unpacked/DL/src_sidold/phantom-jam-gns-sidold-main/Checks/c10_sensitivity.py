"""c10b: report-only sensitivity checks on frozen v4 (amendment 3). Reads data, writes nothing registered.

 1  AstaZero human dying pairs: D, and which lie below 1.05 by more than R2's human p95 error (c9).
 3  UGA labels with the floor set from 0.1 and 0.3 m/s speed noise; UGA noise a second way
    (reported speed vs speed from differenced GPS positions).
 4  UGA and CARMA1 labels under the strict 0.2 m/s consistency rule (pair tables built in a scratch dir).
 5  UGA train and test speed distributions (time-block split of the v4 events).
 6  grow / die / dead-band counts of ACC pairs over all datasets.
All in memory or in a scratch directory (argv[1]).  Run from inside Checks/:  python c10_sensitivity.py SCRATCH
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from c8_dip_floor import DIPS_EXT, MIN_EVENTS, TOL, d_noise_range_rate
from phantomjam.config import load_config, resolve
from phantomjam.events_v2 import pair_quality
from phantomjam.events_v4 import counts, external_split, load_v4_config, run_campaign_v4
from phantomjam.load_campaign import build_campaign

scratch = Path(sys.argv[1])
import os
os.chdir(Path(__file__).resolve().parents[1])
cfg, cfg2, cfg3, cfg4 = load_v4_config()
camps_x = load_config("Configs/campaigns_external.toml")
data_cfg = load_config("Configs/data.toml")
out = {}


def lab(prs, mask=None):
    g = prs if mask is None else prs[mask]
    g = g[g["D"].notna()]
    c = counts(g["label_105"])
    return f"{c['grows']} / {c['dies']} / {c['dead_band']}"


def run(name, camps, floor, split=True):
    c4 = copy.deepcopy(cfg4)
    c4["floor"]["dataset"][name] = floor
    q = pair_quality(name, camps, cfg2["pair_quality"])
    if not q["passes"]:
        return None, q
    sp = external_split(name, camps, c4) if split else None
    cands, events, prs, _ = run_campaign_v4(name, camps, cfg, cfg2, cfg3, c4, sp, q, True)
    return prs, q


# ---- 1: human dying pairs
e = pd.read_parquet("Data/processed/astazero/events_v4.parquet")
h = e[(e["controller_type"] == "human") & e["D"].notna()]
thr_p95 = 0.442      # c9, R2 human-like, 95th pct error, all pairs
d = h[h["D"] < 0.95].sort_values("D")[["event_id", "position", "split", "D", "foll_depth", "lead_depth"]]
d["below_1.05_by"] = 1.05 - d["D"]
d["beyond_p95"] = d["below_1.05_by"] > thr_p95
out["human_dying"] = d.round(3).to_dict("records")
print("HUMAN DYING", len(d), "beyond p95:", int(d["beyond_p95"].sum()))
print(d.round(3).to_string())

# ---- 3: floors
def floor_for(sd, dips=DIPS_EXT + (6.0, 8.0, 10.0, 15.0)):
    for dp in dips:
        lo, hi = d_noise_range_rate(dp, sd, 0.1, n=5000)
        if lo >= 1 - TOL and hi <= 1 + TOL:
            return dp
    return None

noise = json.loads(Path("Results/stats/uga_ev/noise.json").read_text())["summary"]
depths = np.array(noise["leader_depths_v2"])
rows3 = []
for sd in (0.0377, 0.1, 0.3):
    fl = floor_for(sd)
    prs, q = run("uga_ev", camps_x, fl)
    n_ok = int((depths >= fl).sum())
    rows3.append({"sd": sd, "floor": fl, "leader_slowdowns": len(depths), "at_or_above": n_ok,
                  "events": int(prs["event_id"].nunique()), "pairs": len(prs),
                  "with_D": int(prs["D"].notna().sum()), "all": lab(prs),
                  "test": lab(prs, prs["split"] == "test"),
                  "ACC all": lab(prs, prs["controller_type"].str.startswith("ACC"))})
    print(rows3[-1])
out["floors"] = rows3

# ---- 3b: second UGA noise estimate: reported speed vs speed from differenced positions
R = 6371000.0
resid1, resid2 = [], []
rep = []
for f in sorted(Path("Data/raw/uga_ev/rawData").glob("*/*.csv")):
    d_ = pd.read_csv(f)
    t = (pd.to_datetime(d_["Time"], utc=True) - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    lat, lon = np.radians(d_["Latitude"].to_numpy()), np.radians(d_["Longitude"].to_numpy())
    v = d_["Speed"].to_numpy() / 3.6
    x = R * (lon - lon[0]) * np.cos(lat[0])
    y = R * (lat - lat[0])
    dt = np.diff(t)
    ok = np.abs(dt - 0.1) < 0.02
    v_step = np.hypot(np.diff(x), np.diff(y)) / np.where(ok, dt, np.nan)      # speed over each step
    v_mid = 0.5 * (v[1:] + v[:-1])                                           # reported, same instants
    # central difference over 0.2 s, centred on sample i
    v_c = np.hypot(x[2:] - x[:-2], y[2:] - y[:-2]) / np.where(ok[1:] & ok[:-1], dt[1:] + dt[:-1], np.nan)
    for name_, vp, vr, store in (("step", v_step, v_mid, resid1), ("central", v_c, v[1:-1], resid2)):
        # steady 2 s windows: reported speed within 1 m/s range and above 5 m/s
        n = 20
        for s in range(0, len(vp) - n, n):
            w = slice(s, s + n)
            if (np.isfinite(vp[w]).all() and np.ptp(vr[w]) < 1.0 and vr[w].min() > 5.0):
                r = vr[w] - vp[w]
                store.append(r - r.mean())
for nm, st in (("one-step", resid1), ("central 0.2 s", resid2)):
    r = np.concatenate(st)
    sd = 1.4826 * np.median(np.abs(r - np.median(r)))
    out[f"posnoise_{nm}"] = {"pieces": len(st), "robust_sd_of_diff": sd, "sd": float(r.std())}
    print("position-vs-speed", nm, len(st), "pieces, robust SD of difference", round(sd, 4), "SD", round(r.std(), 4))

# ---- 4: strict 0.2 consistency
for name, fl in (("uga_ev", 1.5), ("carma1", 0.75)):
    sc = copy.deepcopy(camps_x)
    c = sc["campaign"][name]
    c["consistency_threshold"] = 0.2
    c["pairs"] = str(scratch / f"{name}_pairs.parquet")
    c["drop_report"] = str(scratch / f"{name}_drop.json")
    base = pd.read_parquet(resolve(camps_x["campaign"][name]["pairs"]), columns=["run_id"])
    dcfg = copy.deepcopy(data_cfg)
    dcfg["consistency"]["threshold"] = 0.2
    pairs, rep_ = build_campaign(name, dcfg, sc["campaign"])
    pairs.to_parquet(c["pairs"], index=False)
    prs, q = run(name, sc, fl)
    cur, _ = run(name, camps_x, fl)
    rec = {"dataset": name, "rows_current": len(base), "rows_strict": len(pairs),
           "passes_A2": bool(q["passes"]), "fails": q.get("fails")}
    if prs is not None and len(prs):
        rec.update({"events": int(prs["event_id"].nunique()), "pairs": len(prs),
                    "with_D": int(prs["D"].notna().sum()), "all": lab(prs),
                    "test": lab(prs, prs["split"] == "test")})
    rec["current_all"] = lab(cur) if cur is not None and len(cur) else None
    print(rec)
    out[f"strict_{name}"] = rec

# ---- 5: UGA speeds by split
p = pd.read_parquet("Data/processed/uga_ev/pairs.parquet", columns=["run_id", "t", "v", "position"])
buf, frac = cfg4["split_external"]["buffer_s"], cfg4["split_external"]["test_fraction"]
sp = []
for rid, g in p.groupby("run_id", observed=True):
    cut = g["t"].min() + (1 - frac) * (g["t"].max() - g["t"].min())
    sp.append(pd.DataFrame({"v": g["v"], "set": np.where(g["t"] >= cut, "test",
                                                           np.where(g["t"] <= cut - buf, "train", "buffer"))}))
sp = pd.concat(sp)
out["speeds"] = {}
for s in ("train", "test"):
    v = sp.loc[sp["set"] == s, "v"]
    out["speeds"][s] = {"rows": int(len(v)), "median": float(v.median()), "p10": float(v.quantile(.1)),
                        "p90": float(v.quantile(.9))}
    print(s, out["speeds"][s])

# ---- 6: ACC counts over all datasets
rows6 = []
for name in cfg4["datasets"]["openacc"] + cfg4["datasets"]["external"]:
    ev = pd.read_parquet(f"Data/processed/{name}/events_v4.parquet")
    if "D" not in ev:
        continue
    ev = ev[ev["D"].notna()]
    for fam, g in (("ACC", ev[ev["controller_type"].str.startswith("ACC")]),
                   ("CACC", ev[ev["controller_type"].str.startswith("CACC")])):
        if len(g):
            c = counts(g["label_105"])
            rows6.append({"dataset": name, "family": fam, **c, "n": len(g)})
out["acc_counts"] = rows6
print(pd.DataFrame(rows6).to_string())
(scratch / "c10.json").write_text(json.dumps(out, indent=1, default=str))
