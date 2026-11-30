"""Amendment 2 (A5 follower-driven dip window, A6 floor, A7 pooled-only Pass 1) on synthetic data."""
import copy
import hashlib
from functools import partial

import numpy as np
import pandas as pd
import pytest

from phantomjam.evaluate import pass1_v2, score_v2
from phantomjam.events import extract_run
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v3 import a8_counts, car_dip, load_v3_config, measure_event_v3

CFG, CFG2, CFG3 = load_v3_config()
DT = 0.1
V0 = 25.0


def smooth(t, t0, dur):
    return 0.5 * (1 - np.cos(np.pi * np.clip((t - t0) / dur, 0, 1)))


def shift(x, lag_s, n):
    lag = int(round(lag_s / DT))
    return np.concatenate([np.zeros(lag), x[: n - lag]])


def make_cars(t, speeds, types=None, present=None):
    n = len(t)
    return {p: {"v": speeds[p], "v_lead": speeds[p - 1], "gap": np.full(n, 25.0),
                "present": np.ones(n, bool) if present is None or p not in present else present[p],
                "type": np.full(n, (types or {}).get(p, "ACC-min"), dtype=object),
                "follower_vehicle": "car", "leader_vehicle": "car"}
            for p in sorted(speeds) if p >= 2}


# ---------------------------------------------------------------- shared scenario (golden hashes)
def scenario():
    """A recovering dip, a recovering dip merged with a held step, a step back up, five cars,
    delays and gains per car, seeded noise. Used for the byte-for-byte checks of v1 and v2."""
    t = np.round(np.arange(0, 600, DT), 1)
    n = len(t)
    dev = (-3.0 * (smooth(t, 50.0, 5.0) - smooth(t, 57.0, 6.0))
           - 3.0 * (smooth(t, 150.0, 4.0) - smooth(t, 156.0, 4.0))
           - 8.0 * smooth(t, 175.0, 15.0) + 8.0 * smooth(t, 400.0, 20.0))
    rng = np.random.default_rng(0)
    speeds = {1: V0 + dev + rng.normal(0, 0.02, n)}
    gains, delays = [1.0, 1.08, 0.97, 1.12, 1.03], [0, 1.0, 1.5, 4.0, 9.0]
    cum = dev
    for p in range(2, 6):
        cum = gains[p - 1] * shift(cum, delays[p - 1], n)
        speeds[p] = V0 + cum + rng.normal(0, 0.02, n)
    return t, speeds[1], make_cars(t, speeds)


def canonical(out) -> str:
    h = hashlib.sha256()
    for rows in out:
        h.update(pd.DataFrame(rows).to_csv(index=False, float_format="%.12g", lineterminator="\n").encode())
    return h.hexdigest()


# Computed with the code before amendment 2 (commit 527b1c2, events.py and events_v2.py unchanged).
GOLDEN_V1 = "f08650d3313f2a92ff235fda3f619c123217f621fe836c97f819c55cc885b8cb"
GOLDEN_V2 = "db5c7b2d1b51486fbdc3fc4763e31dad458467480d88a4992d0aaada07e5f257"


def test_v1_and_v2_outputs_unchanged_byte_for_byte():
    t, lead, cars = scenario()
    assert canonical(extract_run(t, lead, cars, CFG, None)) == GOLDEN_V1
    assert canonical(extract_run_v2(t, lead, cars, CFG, CFG2)) == GOLDEN_V2


def flags_off():
    c = copy.deepcopy(CFG3)
    c["dip_v3"]["rule"] = "window"
    c["floor"]["min_leader_depth_mps"] = 1.0
    return c


def run_v3(t, lead, cars, cfg3=CFG3):
    m = partial(measure_event_v3, cfg3=cfg3, lead_pos=1)
    c, e, p = extract_run_v2(t, lead, cars, CFG, CFG2, measure=m)
    return pd.DataFrame(c), pd.DataFrame(e), pd.DataFrame(p)


def test_flags_off_reproduce_v2_exactly():
    t, lead, cars = scenario()
    v2 = extract_run_v2(t, lead, cars, CFG, CFG2)
    m = partial(measure_event_v3, cfg3=flags_off(), lead_pos=1)
    v3off = extract_run_v2(t, lead, cars, CFG, CFG2, measure=m)
    assert canonical(v3off) == canonical(v2)


def test_v3_runs_on_scenario_and_keeps_events():
    t, lead, cars = scenario()
    _, ev2, _ = (pd.DataFrame(x) for x in extract_run_v2(t, lead, cars, CFG, CFG2))
    _, ev3, pr3 = run_v3(t, lead, cars)
    cols = ["t_fall", "window_start", "window_end", "status", "window_rule", "leader_depth"]
    pd.testing.assert_frame_equal(ev2[cols], ev3[cols])
    assert {"t_arr3", "t_cap", "D_v2", "foll_end_reason"} <= set(pr3.columns)


# ---------------------------------------------------------------- A5
T = np.round(np.arange(0, 400, DT), 1)
N = len(T)
STEP = -8.0 * smooth(T, 100.0, 15.0)          # held step 25 -> 17 m/s
T_ARR = 100.0 + 15.0 * np.arccos(1 - 2 * 7.5 / 8) / np.pi


def test_slow_follower_is_measured_in_full_and_plateau_tie_is_not_truncation():
    slow = -8.8 * smooth(T, 130.0, 20.0)       # car 3 reaches its low point at 150 s, then holds
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N), 3: V0 + slow}
    _, ev, pr = run_v3(T, sp[1], make_cars(T, sp))
    e = ev.iloc[0]
    assert e["t_arr3"] == pytest.approx(T_ARR, abs=0.11)
    assert e["t_cap"] == pytest.approx(e["t_arr3"] + 60.0, abs=1e-9)
    assert e["window_end"] < 150.0 < e["t_cap"]  # v2 window closes before car 3's low point
    p3 = pr.set_index("position").loc[3]
    assert p3["foll_end_reason"] == "cap" and not p3["foll_still_falling"]
    assert p3["D"] == pytest.approx(1.1, abs=1e-6)
    assert p3["D_v2"] < 1.0                     # cut off by the v2 window
    assert p3["no_label_reason"] is None or pd.isna(p3["no_label_reason"])


def test_still_falling_at_cap_is_truncated_and_pair_behind_it_too():
    ramp = -6.0 * np.clip((T - 100.0) / 150.0, 0, 1)   # still falling at the cap (~171.6 s)
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N), 3: V0 + ramp, 4: V0 + shift(STEP, 2.0, N)}
    _, _, pr = run_v3(T, sp[1], make_cars(T, sp))
    p = pr.set_index("position")
    assert p.loc[3, "no_label_reason"] == "follower_truncated" and np.isnan(p.loc[3, "D"])
    assert p.loc[4, "no_label_reason"] == "direct_leader_truncated" and np.isnan(p.loc[4, "D"])
    assert p.loc[2, "D"] == pytest.approx(1.0, abs=1e-6)


def test_merged_recovering_dip_and_held_step_not_cut_at_first_dip():
    dev = -3.0 * (smooth(T, 60.0, 5.0) - smooth(T, 67.0, 5.0)) - 8.0 * smooth(T, 85.0, 15.0)
    sp = {1: V0 + dev}
    for p in (2, 3, 4):
        sp[p] = V0 + shift(dev, 1.0 * (p - 1), N)
    _, ev, pr = run_v3(T, sp[1], make_cars(T, sp))
    assert ev.iloc[0]["window_rule"] == "mixed"
    assert np.allclose(pr["D"], 1.0, atol=1e-6)    # literal A5 would stop after the 3 m/s dip


def test_recovering_dip_v3_equals_v1():
    dip = -3.0 * (smooth(T, 100.0, 6.0) - smooth(T, 110.0, 12.0))
    sp = {1: V0 + dip, 2: V0 + 1.2 * shift(dip, 1.0, N), 3: V0 + 0.96 * shift(dip, 2.0, N)}
    cars = make_cars(T, sp)
    _, _, pr = run_v3(T, sp[1], cars)
    _, _, pr1 = extract_run(T, sp[1], cars, CFG, None)
    assert np.allclose(pr["D"], pd.DataFrame(pr1)["D"])
    assert (pr["foll_end_reason"] == "rise").all()


def test_rise_before_leader_arrival_does_not_stop_the_search():
    bump = 0.7 * (smooth(T, 100.0, 3.0) - smooth(T, 104.0, 3.0))   # car 3 speeds up, then falls
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N), 3: V0 + bump + shift(STEP, 2.0, N)}
    _, _, pr = run_v3(T, sp[1], make_cars(T, sp))
    assert pr.set_index("position").loc[3, "D"] == pytest.approx(1.0, abs=1e-6)


def test_missing_data_ends_the_search():
    pres = np.ones(N, bool)
    pres[T >= T_ARR + 30.0] = False
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N)}
    _, _, pr = run_v3(T, sp[1], make_cars(T, sp, present={2: pres}))
    r = pr.iloc[0]
    assert r["foll_end_reason"] == "data" and r["D"] == pytest.approx(1.0, abs=1e-6)
    assert r["foll_search_end"] == pytest.approx(T_ARR + 30.0 - DT, abs=0.11)


def test_car_dip_strict_still_falling():
    v = np.array([5.0] * 10 + [4.0, 3.0, 3.0])
    pres = np.ones(len(v), bool)
    d = car_dip(v, pres, 0, 10, 10, 12, 12, 0.5)
    assert not d["still_falling"] and d["low"] == 3.0          # tie with an earlier sample
    d = car_dip(np.array([5.0] * 10 + [4.0, 3.0, 2.9]), pres, 0, 10, 10, 12, 12, 0.5)
    assert d["still_falling"] and d["end_reason"] == "cap"


# ---------------------------------------------------------------- A6 and A8
def test_floor_075_labels_pairs_the_1_mps_floor_removed():
    dip = -3.0 * (smooth(T, 100.0, 6.0) - smooth(T, 110.0, 12.0))
    sp = {1: V0 + dip, 2: V0 + 0.28 * shift(dip, 1.0, N), 3: V0 + 0.28 * shift(dip, 2.0, N)}
    cars = make_cars(T, sp)
    _, ev, pr = run_v3(T, sp[1], cars)
    p3 = pr.set_index("position").loc[3]
    assert 0.75 <= p3["lead_depth"] < 1.0 and np.isfinite(p3["D"])
    assert p3["no_label_reason_v2"] == "leader_dip_below_floor"
    a8 = a8_counts(pr.assign(controller_type="ACC-min"), ev, CFG, CFG3)
    assert a8["floor_removed"]["1.0"]["by_position"] == {3: 1}
    assert a8["floor_removed"]["0.75"]["total"] == 0


# ---------------------------------------------------------------- A7
def table(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(40):
        ct = ("ACC-min", "human")[e % 2]
        for p in (2, 3, 4, 5):
            D = 1.0 + rng.normal(0.1, 0.1) - (0.3 if e % 3 == 0 else 0.0)
            rows.append({"event_id": f"e{e:02d}", "pair_id": p, "D": D,
                         "label": 1.0 if D > 1.05 else (0.0 if D < 0.95 else np.nan),
                         "scored": True, "controller_type": ct, "vehicle": "car",
                         "setting": "min" if ct == "ACC-min" else "none"})
    return pd.DataFrame(rows)


def test_pass1_v2_pooled_only_and_within_type_reported():
    ev = table()
    key = ev[["event_id", "pair_id"]]
    model = score_v2(key.assign(D_hat=ev["D"] + 0.01 * np.arange(len(ev)) % 0.05), ev, n_boot=50)
    b1 = score_v2(key.assign(D_hat=np.where(ev["controller_type"] == "human", 0.9, 1.4)), ev,
                  n_boot=50)
    b2 = score_v2(key.assign(D_hat=-ev["D"]), ev, n_boot=50)
    out = pass1_v2(model, {"b1": b1, "b2": b2})
    assert out["judged_on"] == "overall" and out["passed"] is True
    assert set(out["within_type"]) == {"ACC-min", "human"}
    for r in out["within_type"].values():
        assert r["judged"] is False and r["baselines"]["b1"] == "undefined"
        assert np.isfinite(r["spearman"]) and "spearman_lo" in r and "n_pairs" in r
    # the within-type undefined value never makes the pooled verdict undecided
    assert out["reason"] is None
