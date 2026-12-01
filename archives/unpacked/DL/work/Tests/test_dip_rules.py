"""Candidate dip rules R0 to R3 (phantomjam.dip_rules), synthetic data only."""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from phantomjam.dip_rules import car_dip_rule, measure_event_rule
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v3 import measure_event_v3
from test_events_v3 import CFG, CFG2, CFG3, N, STEP, T, V0, make_cars, scenario, shift, smooth

DIP = {"rule": "R0", "arrive_tol_mps": 0.5, "cap_s": 60.0, "rise_mps": 0.5, "hold_s": 5.0,
       "return_tol_mps": 1.0}
SHARED = ["position", "controller_type", "lead_start", "lead_min", "lead_depth", "foll_start",
          "foll_min", "foll_depth", "t_foll_min", "D", "no_label_reason", "scored", "foll_recovered",
          "foll_min_in_last_5s", "makridis_foll", "makridis_lead", "ciuffo_linf_foll",
          "ciuffo_linf_lead", "label_105", "label_102", "label_100", "label", "t_arr3", "t_cap",
          "foll_search_end", "foll_end_reason", "foll_still_falling", "lead_still_falling",
          "foll_lower_before_cap", "lead_lower_before_cap", "lower_before_cap"]


def run_rule(t, lead, cars, rule, **kw):
    m = partial(measure_event_rule, dip={**DIP, "rule": rule, **kw}, floor=0.75, lead_pos=1)
    return [pd.DataFrame(x) for x in extract_run_v2(t, lead, cars, CFG, CFG2, measure=m)]


def test_r0_equals_v3_exactly():
    t, lead, cars = scenario()
    m3 = partial(measure_event_v3, cfg3=CFG3, lead_pos=1)
    _, e3, p3 = (pd.DataFrame(x) for x in extract_run_v2(t, lead, cars, CFG, CFG2, measure=m3))
    _, e0, p0 = run_rule(t, lead, cars, "R0")
    pd.testing.assert_frame_equal(p3[SHARED], p0[SHARED])
    pd.testing.assert_frame_equal(e3, e0)


def _wobble_then_fall():
    """Car 3 rises 0.7 m/s after the leader's arrival (a wobble), then falls 3 m/s further."""
    wob = 0.7 * (smooth(T, 120.0, 3.0) - smooth(T, 124.0, 3.0)) - 3.0 * smooth(T, 128.0, 8.0)
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N), 3: V0 + shift(STEP, 2.0, N) + wob}
    return sp


@pytest.mark.parametrize("rule,stops_early", [("R0", True), ("R1", False), ("R2", False),
                                              ("R3", False)])
def test_wobble_before_low_point(rule, stops_early):
    sp = _wobble_then_fall()
    _, _, pr = run_rule(T, sp[1], make_cars(T, sp), rule)
    p3 = pr.set_index("position").loc[3]
    true_D = 11.0 / 8.0
    if stops_early:
        assert p3["D"] == pytest.approx(1.0, abs=1e-3) and p3["lower_before_cap"]
    else:
        assert p3["D"] == pytest.approx(true_D, abs=1e-3) and not p3["lower_before_cap"]


def test_r1_rise_must_hold():
    v = np.array([10.0] * 10 + [9.0, 8.0, 8.6, 8.0, 7.0] + [7.6] * 60)
    pres = np.ones(len(v), bool)
    r0 = car_dip_rule(v, pres, 0, 10, 10, len(v) - 1, len(v) - 1, "R0")
    r1 = car_dip_rule(v, pres, 0, 10, 10, len(v) - 1, len(v) - 1, "R1")
    assert r0["low"] == 8.0 and r0["stopped"]
    assert r1["low"] == 7.0 and r1["stopped"] and r1["k_last"] == 15


def test_r3_return_to_band_and_never_left():
    v = np.array([10.0] * 10 + [9.5, 8.5, 8.0, 8.5, 9.2, 7.0, 7.0])
    pres = np.ones(len(v), bool)
    r3 = car_dip_rule(v, pres, 0, 10, 10, len(v) - 1, len(v) - 1, "R3")
    assert r3["low"] == 8.0 and r3["k_last"] == 14 and r3["stopped"]
    flat = np.array([10.0] * 10 + [9.6, 9.4, 9.5, 9.3, 9.45])
    r3 = car_dip_rule(flat, np.ones(len(flat), bool), 0, 10, 10, 14, 14, "R3")
    assert not r3["stopped"] and r3["low"] == 9.3 and r3["end_reason"] == "cap"


def test_r2_is_the_capped_minimum_and_respects_missing_data():
    v = np.array([10.0] * 10 + [9.0, 7.0, 9.5, 8.0, 6.0, 9.0])
    pres = np.ones(len(v), bool)
    assert car_dip_rule(v, pres, 0, 10, 10, 13, 15, "R2")["low"] == 7.0      # cap at 13
    pres[14] = False
    r = car_dip_rule(v, pres, 0, 10, 10, 15, 15, "R2")
    assert r["low"] == 7.0 and r["end_reason"] == "data" and r["k_last"] == 13
