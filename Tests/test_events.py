"""Event, dip and label rules on synthetic platoons with known depth ratios (no real data)."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.config import load_config
from phantomjam.events import (detect_slowdowns, extract_run, label, make_split_of, merge_events)

CFG = load_config("Configs/events.toml")
DT = 0.1
V0 = 20.0


def dip_shape(t, t0, depth, fall=6.0, hold=8.0, rise=15.0):
    """Deviation (<= 0) of a recovering cosine dip that starts at t0."""
    d = np.zeros_like(t)
    a = (t >= t0) & (t < t0 + fall)
    d[a] = -depth * 0.5 * (1 - np.cos(np.pi * (t[a] - t0) / fall))
    b = (t >= t0 + fall) & (t < t0 + fall + hold)
    d[b] = -depth
    c = (t >= t0 + fall + hold) & (t < t0 + fall + hold + rise)
    d[c] = -depth * 0.5 * (1 + np.cos(np.pi * (t[c] - t0 - fall - hold) / rise))
    return d


def platoon(t, lead_dev, scales, delay=1.0):
    """Car speeds: car i follows the leader's deviation, delayed by (i-1)*delay, times scales[i-1].
    The true D of pair p is scales[p-1] / scales[p-2]."""
    speeds = {1: V0 + lead_dev}
    for i, s in enumerate(scales[1:], start=2):
        lag = int(round((i - 1) * delay / DT))
        dev = np.concatenate([np.zeros(lag), lead_dev[: len(t) - lag]])
        speeds[i] = V0 + s * dev
    return speeds


def cars_from(speeds, t, drop=None, types="ACC-min"):
    cars = {}
    for p in range(2, len(speeds) + 1):
        pres = np.ones(len(t), dtype=bool)
        if drop and drop[0] == p:
            pres[drop[1]] = False
        cars[p] = {"v": speeds[p], "v_lead": speeds[p - 1], "gap": np.full(len(t), 25.0),
                   "present": pres, "type": np.full(len(t), types, dtype=object)}
    return cars


def run(speeds, t, **kw):
    split_of = kw.pop("split_of", None)
    cands, events, pairs = extract_run(t, speeds[1], cars_from(speeds, t, **kw), CFG, split_of)
    return pd.DataFrame(cands), pd.DataFrame(events), pd.DataFrame(pairs)


T = np.round(np.arange(0, 300, DT), 1)


def test_known_D_and_labels():
    lead = dip_shape(T, 100.0, 3.0)
    scales = [1.0, 1.2, 1.2 * 0.8, 1.2 * 0.8 * 1.03, 1.2 * 0.8 * 1.03 * 0.9]
    _, ev, pr = run(platoon(T, lead, scales), T)
    assert list(ev["status"]) == ["analysed"]
    D = pr.set_index("position")["D"]
    np.testing.assert_allclose(D.loc[[2, 3, 4, 5]], [1.2, 0.8, 1.03, 0.9], atol=1e-9)
    p = pr.set_index("position")
    assert list(p["label_105"].loc[[2, 3, 4, 5]].fillna(-1)) == [1, 0, -1, 0]   # 1.03: dead band
    assert list(p["label_102"].loc[[2, 3, 4, 5]].fillna(-1)) == [1, 0, 1, 0]
    assert list(p["label_100"].loc[[2, 3, 4, 5]].fillna(-1)) == [1, 0, 1, 0]
    assert p["foll_recovered"].all() and not p["foll_min_in_last_5s"].any()
    # Makridis Eq. 6 and Ciuffo L-inf agree with D on a pure dip
    assert list(p["makridis_grows"].loc[[2, 3, 4, 5]]) == [True, False, True, False]
    np.testing.assert_allclose(p["ciuffo_ratio"].loc[[2, 3, 4, 5]], [1.2, 0.8, 1.03, 0.9], atol=1e-9)


def test_label_thresholds():
    assert label(1.051, 1.05) == 1 and label(0.949, 1.05) == 0
    assert np.isnan(label(1.05, 1.05)) and np.isnan(label(0.95, 1.05))
    assert label(1.0001, 1.0) == 1 and label(0.9999, 1.0) == 0 and np.isnan(label(1.0, 1.0))
    assert np.isnan(label(np.nan, 1.05))


def test_fall_start_is_first_qualifying_sample():
    v = np.full(len(T), V0)
    ramp = (T >= 100) & (T < 104)
    v[ramp] = V0 - (T[ramp] - 100)
    v[(T >= 104) & (T < 120)] = V0 - 4
    v[T >= 120] = V0
    s = detect_slowdowns(v, CFG["event"])
    assert len(s) == 1 and s[0].status == "recovering"
    # speed reaches 18 m/s at 102.0 s; the first k with that inside its next 10 s is 92.0 s
    assert T[s[0].k_fall] == pytest.approx(92.0)
    assert T[s[0].k_hit] == pytest.approx(102.0)
    assert T[s[0].k_rec] == pytest.approx(120.0)      # back to >= 19 m/s


def test_non_recovering_leader_is_not_an_event():
    v = np.full(len(T), V0)
    v[T >= 100] = V0 - 3.0
    cands, ev, pr = run({1: v, 2: v, 3: v, 4: v, 5: v}, T)
    assert list(cands["slowdown_status"]) == ["non_recovering"]
    assert len(ev) == 0 and len(pr) == 0


def test_non_recovering_follower_dip_is_kept():
    lead = dip_shape(T, 100.0, 3.0)
    sp = platoon(T, lead, [1, 1, 1, 1, 1])
    end = 100.0 + 29.0 + 20.0                        # window end: recovery + 20 s (approx)
    sp[5] = sp[5].copy()
    sp[5][T >= 103.0] = V0 - 4.0                     # the last car drops and stays down
    _, ev, pr = run(sp, T)
    p5 = pr.set_index("position").loc[5]
    assert ev["status"].iloc[0] == "analysed"
    assert not p5["foll_recovered"]
    assert np.isfinite(p5["D"]) and p5["D"] > 1.05   # kept and labelled
    assert ev["window_end"].iloc[0] < end + 5


def test_overlapping_dips_merge():
    lead = dip_shape(T, 100.0, 3.0) + dip_shape(T, 150.0, 4.0)
    _, ev, pr = run(platoon(T, lead, [1, 1.1, 1.21, 1.21, 1.21]), T)
    assert len(ev) == 1 and ev["n_merged"].iloc[0] == 2
    assert ev["t_fall"].iloc[0] < 100 and ev["t_rec"].iloc[0] > 150
    # the deeper second dip sets every depth
    assert ev["leader_depth"].iloc[0] == pytest.approx(4.0, abs=1e-9)
    np.testing.assert_allclose(pr.sort_values("position")["D"], [1.1, 1.1, 1.0, 1.0], atol=1e-9)


def test_separate_dips_do_not_merge():
    lead = dip_shape(T, 60.0, 3.0) + dip_shape(T, 200.0, 3.0)
    _, ev, _ = run(platoon(T, lead, [1, 1, 1, 1, 1]), T)
    assert len(ev) == 2 and (ev["n_merged"] == 1).all()


def test_event_crossing_the_acc_max_cut():
    t = np.round(np.arange(0, 1000, DT), 1)
    lead = dip_shape(t, 300.0, 3.0) + dip_shape(t, 690.0, 3.0) + dip_shape(t, 850.0, 3.0)
    run_pairs = pd.DataFrame({"t": t})
    split_cfg = {"test": [], "val": [], "time_blocks": {"runs": ["r"], "test_fraction": 0.3,
                                                        "buffer_s": 60.0}}
    split_of = make_split_of("r", run_pairs, split_cfg)
    cut = 0.7 * 999.9
    _, ev, pr = run(platoon(t, lead, [1, 1, 1, 1, 1]), t, split_of=split_of)
    assert list(ev["status"]) == ["analysed", "split_boundary", "analysed"]
    assert list(ev["split"]) == ["train", "excluded_boundary", "test"]
    # an event just inside the buffer is excluded too
    t_fall_buffer = cut - 60.0 - 40.0
    lead2 = dip_shape(t, t_fall_buffer, 3.0)
    _, ev2, _ = run(platoon(t, lead2, [1, 1, 1, 1, 1]), t, split_of=split_of)
    assert cut - 60.0 < ev2["window_end"].iloc[0] < cut
    assert list(ev2["status"]) == ["split_boundary"]


def test_dropped_sample_and_truncation():
    lead = dip_shape(T, 100.0, 3.0)
    sp = platoon(T, lead, [1, 1, 1, 1, 1])
    k = int(np.flatnonzero(T == 110.0)[0])
    _, ev, pr = run(sp, T, drop=(4, k))
    assert list(ev["status"]) == ["needs_dropped_sample"] and len(pr) == 0
    lead_end = dip_shape(T, 270.0, 3.0)              # recovery + 20 s runs past 300 s
    _, ev, _ = run(platoon(T, lead_end, [1, 1, 1, 1, 1]), T)
    assert list(ev["status"]) == ["truncated"]


def test_small_direct_leader_dip_gets_no_label():
    lead = dip_shape(T, 100.0, 3.0)
    _, ev, pr = run(platoon(T, lead, [1, 0.3, 0.3, 0.3, 0.3]), T)   # car 2 dips 0.9 m/s
    p = pr.set_index("position")
    assert np.isfinite(p.loc[2, "D"]) and p.loc[2, "label_105"] == 0
    assert (p.loc[[3, 4, 5], "no_label_reason"] == "leader_dip_below_floor").all()
    assert p.loc[[3, 4, 5], "D"].isna().all() and p.loc[[3, 4, 5], "label"].isna().all()


def test_controller_change_and_slow_prefall():
    lead = dip_shape(T, 100.0, 3.0)
    sp = platoon(T, lead, [1, 1.2, 1.2, 1.2, 1.2])
    cars = cars_from(sp, T)
    cars[3]["type"] = cars[3]["type"].copy()
    cars[3]["type"][T >= 110.0] = "human"
    _, _, pr = extract_run(T, sp[1], cars, CFG, None)
    p = pd.DataFrame(pr).set_index("position")
    assert p.loc[3, "no_label_reason"] == "controller_change" and np.isnan(p.loc[3, "D"])
    # a follower crawling below 2 m/s before the fall is labelled but not scored
    slow = {i: v - 18.5 for i, v in sp.items()}                    # 1.5 m/s cruising
    slow[1] = sp[1] - 17.0                                           # leader at 3 m/s
    _, _, pr2 = run(slow, T)
    p2 = pr2.set_index("position")
    assert np.isfinite(p2.loc[2, "D"]) and not p2.loc[2, "scored"] and np.isnan(p2.loc[2, "label"])


def test_merge_events_respects_windows():
    from phantomjam.events import Slowdown
    s = [Slowdown(100, 150, 300, 20.0, "recovering"), Slowdown(540, 560, 700, 20.0, "recovering"),
         Slowdown(800, 820, 900, 20.0, "non_recovering")]
    ev = merge_events(s, 50, 200)
    # window 1 ends at 300 + 200 = 500; window 2 starts at 540 - 50 = 490 -> overlap, merged
    assert len(ev) == 1 and ev[0].n_merged == 2 and ev[0].k_rec == 700
