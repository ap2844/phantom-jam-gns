"""Parser checks on a small synthetic platoon file written at test time (no real data)."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.load_openacc import (EXPECTED_COLUMNS, build_file, chunk_labels, controller_type,
                                     inconsistent, read_metadata, segments)

VEH = ["Audi(A8)", "Tesla(Model3)", "BMW(X5)", "Audi(A6)", "Mercedes(AClass)"]


def write_file(path, n=3000, acc=1, setting="min", driver="ACC", spike_at=None, far_at=None):
    t = 1.0 + 0.1 * np.arange(n)
    v = np.zeros((n, 5))
    v[:, 0] = 20 + 2 * np.sin(2 * np.pi * t / 120)
    gaps = np.zeros((n, 4))
    gaps[0] = 25.0
    for i in range(1, 5):
        v[:, i] = 20 + 2 * np.sin(2 * np.pi * (t - 1.5 * i) / 120)
    for i in range(4):  # gap integrates dv exactly (trapezoid)
        dv = v[:, i] - v[:, i + 1]
        gaps[1:, i] = 25.0 + np.cumsum(0.05 * (dv[1:] + dv[:-1]))
    if spike_at is not None:
        gaps[spike_at, 0] += 2.0  # an inconsistent jump in IVS1
    if far_at is not None:
        gaps[far_at[0]:far_at[1], 0] = 130.0
    df = pd.DataFrame({"Time": t})
    for i in range(5):
        for q in ("Speed", "Lat", "Lon", "Alt", "E", "N", "U"):
            df[f"{q}{i + 1}"] = v[:, i] if q == "Speed" else 0.0
    for i in range(5):
        df[f"Driver{i + 1}"] = "ACC" if i == 0 else driver
    for i in range(4):
        df[f"IVS{i + 1}"] = gaps[:, i]
    df = df[EXPECTED_COLUMNS]
    with open(path, "w") as fh:
        fh.write("Date,4,7,2019,,,\nVehicle_order," + ",".join(VEH) + ",,\nNumber_of_vehicles,5,,\n"
                 f"ACC,{acc},,\nDistance_setting,{setting}\n")
        df.to_csv(fh, index=False)
    return v, gaps


CFG = {"sampling": {"dt": 0.1}, "gap": {"min": 0.5, "max": 120.0},
       "savgol": {"window": 11, "polyorder": 2},
       "consistency": {"threshold": 0.2, "mode": "absolute", "sdot": "savgol",
                       "relative_reference": {"dv_floor": 0.5}},
       "chunks": {"length_s": 60.0, "min_fragment_s": 60.0, "tail": "merge"}}


def test_metadata(tmp_path):
    p = tmp_path / "ASta_040719_platoon7.csv"
    write_file(p)
    m = read_metadata(p)
    assert m == {"date": "2019-07-04", "vehicle_order": VEH, "n_vehicles": 5, "acc": 1,
                 "distance_setting": "min"}


def test_controller_type_mapping():
    assert controller_type("Human", {"acc": 0, "distance_setting": "none"}) == "human"
    assert controller_type("ACC", {"acc": 1, "distance_setting": "max"}) == "ACC-max"
    with pytest.raises(ValueError):
        controller_type("ACC", {"acc": 0, "distance_setting": "none"})
    with pytest.raises(ValueError):
        controller_type("Human", {"acc": 1, "distance_setting": "min"})


def test_pair_table_columns_and_values(tmp_path):
    p = tmp_path / "ASta_040719_platoon7.csv"
    v, gaps = write_file(p)
    pairs, rep = build_file(p, CFG)
    assert len(pairs) == 4 * 3000
    r2 = pairs[pairs["position"] == 2].reset_index(drop=True)
    assert (r2["follower_vehicle"] == "Tesla(Model3)").all()
    assert (r2["leader_vehicle"] == "Audi(A8)").all()
    assert (r2["controller_type"] == "ACC-min").all()
    np.testing.assert_allclose(r2["v"], v[:, 1])
    np.testing.assert_allclose(r2["v_lead"], v[:, 0])
    np.testing.assert_allclose(r2["gap"], gaps[:, 0])
    np.testing.assert_allclose(r2["dv"], v[:, 0] - v[:, 1])
    np.testing.assert_allclose(r2["x_lead"] - r2["x"], r2["gap"])
    # Savitzky-Golay acceleration of a smooth signal matches the analytic derivative
    t = r2["t"].to_numpy()
    a_true = 2 * (2 * np.pi / 120) * np.cos(2 * np.pi * (t - 1.5) / 120)
    np.testing.assert_allclose(r2["a"].iloc[10:-10], a_true[10:-10], atol=1e-3)
    # 300 s -> five 60 s chunks per follower
    assert r2["chunk_id"].nunique() == 5
    assert rep["pairs"]["position2"]["rows_kept"] == 3000


def test_rules_drop_and_report(tmp_path):
    p = tmp_path / "ASta_040719_platoon7.csv"
    write_file(p, spike_at=1500, far_at=(100, 150))
    pairs, rep = build_file(p, CFG)
    r = rep["pairs"]["position2"]
    assert r["dropped_gap_range"] == 50
    assert r["dropped_consistency"] > 0
    # samples 0-99 form a 10 s fragment before the far-gap block: dropped as a short fragment
    assert r["short_fragments"] >= 1
    assert r["dropped_short_fragment"] >= 90  # a few edge samples go to the consistency rule first
    assert r["rows_total"] == (r["dropped_gap_range"] + r["dropped_consistency"]
                               + r["dropped_short_fragment"] + r["dropped_chunk_tail"]
                               + r["rows_kept"])
    assert rep["pairs"]["position3"]["rows_kept"] == 3000  # other followers untouched


def test_consistency_readings():
    sdot = np.array([1.0, 1.0, 0.0, 0.3])
    dv = np.array([1.1, 2.0, 0.1, 0.0])
    assert inconsistent(sdot, dv, "absolute", 0.2).tolist() == [False, True, False, True]
    with pytest.raises(ValueError, match="dv_floor"):
        inconsistent(sdot, dv, "relative", 0.2)
    # relative: |err| > 0.2 * max(|dv|, 0.5)
    assert inconsistent(sdot, dv, "relative", 0.2, 0.5).tolist() == [False, True, False, True]
    assert inconsistent(np.array([1.0]), np.array([1.15]), "relative", 0.2, 0.5).tolist() == [False]


def test_segments_and_chunks():
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert segments(m) == [(0, 2), (3, 6), (8, 9)]
    lab = chunk_labels(1500, 600, "merge")
    assert lab.max() == 1 and (lab == 1).sum() == 900
    lab = chunk_labels(1500, 600, "drop")
    assert (lab == -1).sum() == 300
