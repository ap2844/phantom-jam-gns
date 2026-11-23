"""Event rule v2 (A1) and data quality per pair (A2), amended analysis, on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.events import extract_run
from phantomjam.events_v2 import (RULE_V1, RULE_V2, extract_run_v2, load_v2_config,
                                  pair_quality_from_audit, scoring_units)

CFG, CFG2 = load_v2_config()
DT = 0.1
V0 = 25.0
T = np.round(np.arange(0, 300, DT), 1)


def smooth(t, t0, dur):
    return 0.5 * (1 - np.cos(np.pi * np.clip((t - t0) / dur, 0, 1)))


def platoon(lead_dev, scales, delay=1.0):
    speeds = {1: V0 + lead_dev}
    for i, s in enumerate(scales[1:], start=2):
        lag = int(round((i - 1) * delay / DT))
        dev = np.concatenate([np.zeros(lag), lead_dev[: len(T) - lag]])
        speeds[i] = V0 + s * dev
    return speeds


def cars_from(speeds):
    return {p: {"v": speeds[p], "v_lead": speeds[p - 1], "gap": np.full(len(T), 25.0),
                "present": np.ones(len(T), bool), "type": np.full(len(T), "ACC-min", dtype=object)}
            for p in range(2, len(speeds) + 1)}


def run_v2(speeds):
    c, e, p = extract_run_v2(T, speeds[1], cars_from(speeds), CFG, CFG2)
    return pd.DataFrame(c), pd.DataFrame(e), pd.DataFrame(p)


def test_held_step_is_an_event_with_deceleration_window():
    step = -8.0 * smooth(T, 100.0, 15.0)                 # 25 -> 17 m/s over 15 s, held to the end
    scales = [1.0, 1.0, 1.0, 1.0, 1.0]
    cands, ev, pr = run_v2(platoon(step, scales))
    assert list(cands["slowdown_status"]) == ["non_recovering_held"]
    e = ev.iloc[0]
    assert e["status"] == "analysed" and e["window_rule"] == RULE_V2
    # leader first within 0.5 m/s of 17 m/s: smooth() = 7.5/8
    t_arr = 100.0 + 15.0 * np.arccos(1 - 2 * 7.5 / 8) / np.pi
    assert e["t_arr"] == pytest.approx(t_arr, abs=0.11)
    assert e["window_end"] == pytest.approx(e["t_arr"] + 20.0, abs=1e-6)
    assert e["leader_depth"] == pytest.approx(8.0, abs=1e-6)
    assert np.allclose(pr["D"], 1.0, atol=1e-6)          # a neutral platoon reads 1 on a step


def test_step_that_does_not_hold_is_counted_not_analysed():
    dev = -6.0 * smooth(T, 100.0, 8.0) + 4.0 * smooth(T, 110.0, 4.0)   # down 6, up 4: no recovery
    cands, ev, _ = run_v2(platoon(dev, [1.0, 1.0]))
    assert list(cands["slowdown_status"]) == ["non_recovering_no_hold"]
    assert ev.empty


def test_recovering_dip_keeps_its_v1_window_and_D():
    dip = -3.0 * (smooth(T, 100.0, 6.0) - smooth(T, 110.0, 12.0))
    speeds = platoon(dip, [1.0, 1.2, 1.2 * 0.8])
    _, ev, pr = run_v2(speeds)
    _, ev1, pr1 = extract_run(T, speeds[1], cars_from(speeds), CFG, None)
    assert ev.iloc[0]["window_rule"] == RULE_V1
    assert ev.iloc[0]["window_end"] == pd.DataFrame(ev1).iloc[0]["window_end"]
    assert np.allclose(pr["D"], pd.DataFrame(pr1)["D"])


def test_recovering_dip_then_held_step_merge():
    dev = (-3.0 * (smooth(T, 60.0, 5.0) - smooth(T, 67.0, 5.0))
           - 8.0 * smooth(T, 85.0, 15.0))
    cands, ev, _ = run_v2(platoon(dev, [1.0, 1.0]))
    assert list(cands["slowdown_status"]) == ["recovering", "non_recovering_held"]
    assert len(ev) == 1 and ev.iloc[0]["window_rule"] == "mixed" and ev.iloc[0]["n_merged"] == 2


def audit(rs_by_file, gap=True, speed=True, followers=3):
    return {"summary": {"has_gap_column": gap, "has_per_car_speed": speed,
                        "max_followers_in_a_file": followers},
            "files": {f: {"gap_check": {f"pair{p}": {"r": r} for p, r in rs.items()}}
                      for f, rs in rs_by_file.items()}}


PQ = CFG2["pair_quality"]


def test_pair_quality_rules():
    q = pair_quality_from_audit("x", audit({"a.csv": {2: 0.995, 3: 0.97, 4: None},
                                            "b.csv": {2: 0.999, 3: -0.2}}), PQ)
    assert q["files"]["a.csv"]["passing_pairs"] == [2]
    assert q["files"]["b.csv"]["excluded_negative_r"] and q["files"]["b.csv"]["passing_pairs"] == []
    assert (q["pairs"], q["pairs_passing"], q["pairs_failing_r"], q["pairs_in_excluded_files"]) == (5, 1, 2, 2)
    assert q["passes"]
    one = pair_quality_from_audit("y", audit({"a.csv": {2: 0.999}}, followers=1), PQ)
    assert one["passes"]                                  # one follower is enough under A2
    none = pair_quality_from_audit("z", audit({"a.csv": {2: 0.9}}), PQ)
    assert not none["passes"]
    nogap = pair_quality_from_audit("w", audit({}, gap=False, speed=False, followers=0), PQ)
    assert not nogap["passes"] and "no gap column" in nogap["fails"]


def test_mixed_type_event_split_into_units():
    prs = pd.DataFrame({"event_id": ["e1", "e1", "e2", "e2"],
                        "controller_type": ["human", "ACC-min", "ACC-min", "ACC-min"]})
    assert list(scoring_units(prs)) == ["e1_human", "e1_ACC-min", "e2", "e2"]
