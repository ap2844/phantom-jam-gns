"""General-layout reader and pair-table builder on a small synthetic file (no real data)."""
import numpy as np

from phantomjam.audit_campaign import gap_check, pooled_r
from phantomjam.load_campaign import build_file, car_columns, direct_pairs, read_generic

CFG = {"sampling": {"dt": 0.1}, "gap": {"min": 0.5, "max": 120.0},
       "savgol": {"window": 11, "polyorder": 2},
       "consistency": {"threshold": 0.2, "mode": "absolute", "sdot": "savgol"},
       "chunks": {"length_s": 60.0, "min_fragment_s": 60.0, "tail": "merge"}}
CCFG = {"setting_map": {"S": "min", "L": "max", "short": "min", "long": "max"},
        "mixed_settings": ["SL"], "_long_vehicles": {"f": ["CAR_C"]}}


def write(path, n=2000, setting="S", missing_at=None, driver_switch=None, drop_car2=False):
    t = 100.0 + 0.1 * np.arange(n)
    v = [12 + np.sin(2 * np.pi * (t - 2 * i) / 60) for i in range(4)]
    gaps = []
    for i in range(3):
        dv = v[i] - v[i + 1]
        gaps.append(20 + np.concatenate([[0], np.cumsum(0.05 * (dv[1:] + dv[:-1]))]))
    cols = {"Time": t}
    for i in range(4):
        if drop_car2 and i == 1:
            continue
        cols[f"Speed{i + 1}"] = v[i]
    for i in range(3):
        if drop_car2 and i in (0, 1):
            continue
        cols[f"IVS{i + 1}"] = gaps[i]
    if driver_switch is not None:
        d = np.array(["ACC"] * n, dtype=object)
        d[driver_switch:] = "Human"
        cols["Driver3"] = d
    lines = ["Date,8,10,2019,,", "Vehicle_order,LEAD,CAR_B,CAR_C,CAR_D,", "Number_of_vehicles,4",
             "ACC,1", f"Distance_setting,{setting}", ",".join(cols)]
    for k in range(n):
        row = []
        for c, x in cols.items():
            if missing_at is not None and c == "IVS2" and k == missing_at:
                row.append("")
            else:
                row.append(str(x[k]))
        lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n")
    return v, gaps


def test_reader_and_pairs(tmp_path):
    p = tmp_path / "f.csv"
    write(p, missing_at=1000, driver_switch=1500)
    meta, df = read_generic(p)
    assert meta["date"] == "2019-10-08" and meta["vehicle_order"] == ["LEAD", "CAR_B", "CAR_C", "CAR_D"]
    assert direct_pairs(car_columns(df)) == [2, 3, 4]
    pairs, rep = build_file(p, CFG, CCFG, "test")
    r3 = rep["pairs"]["position3"]
    assert r3["dropped_missing"] >= 1                     # the blank IVS2 cell (and its filter edge)
    assert r3["rows_kept"] + r3["dropped_missing"] + r3["dropped_short_fragment"] == 2000
    types = pairs[pairs["position"] == 3]["controller_type"].unique()
    assert set(types) == {"ACC-min", "human"}             # Driver3 switches mid-file
    assert set(pairs[pairs["position"] == 2]["controller_type"]) == {"ACC-min"}
    np.testing.assert_allclose(pairs["dv"], pairs["v_lead"] - pairs["v"])


def test_mixed_setting_and_missing_car(tmp_path):
    p = tmp_path / "f.csv"
    write(p, setting="SL", drop_car2=True)
    pairs, rep = build_file(p, CFG, CCFG, "test")
    assert rep["direct_pairs"] == [4]                     # car 2 absent: only the 3 -> 4 pair is direct
    assert set(pairs["controller_type"]) == {"ACC-min"}   # CAR_D is short
    p2 = tmp_path / "g.csv"
    write(p2, setting="SL")
    ccfg = {**CCFG, "_long_vehicles": {"g": ["CAR_C"]}}
    pairs2, _ = build_file(p2, CFG, ccfg, "test")
    t = pairs2.groupby("position")["controller_type"].first()
    assert t[3] == "ACC-max" and t[2] == "ACC-min"


def test_gap_check_and_pooled_r(tmp_path):
    p = tmp_path / "f.csv"
    write(p)
    _, df = read_generic(p)
    checks = [gap_check(df, k, 0.1, CFG["savgol"], 1.0) for k in (2, 3, 4)]
    assert all(c["r"] > 0.999 for c in checks)
    assert pooled_r(checks) > 0.999
    df["IVS1"] = df["IVS1"] + np.random.default_rng(0).normal(0, 0.5, len(df))
    noisy = gap_check(df, 2, 0.1, CFG["savgol"], 1.0)
    assert noisy["r"] < 0.9
