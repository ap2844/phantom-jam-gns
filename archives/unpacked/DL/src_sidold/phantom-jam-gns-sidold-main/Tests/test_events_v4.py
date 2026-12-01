"""Amendment 3 (A9 dip rule R2 with the next-slowdown boundary, A10 floors and split), synthetic data."""
import copy
from functools import partial

import numpy as np
import pandas as pd
import pytest

from phantomjam.events import extract_run, make_split_of
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v3 import measure_event_v3
from phantomjam.events_v4 import load_v4_config, measure_event_v4, next_fall_index
from test_dip_rules import _wobble_then_fall
from test_events_v3 import (CFG, CFG2, CFG3, GOLDEN_V1, GOLDEN_V2, N, STEP, T, V0, canonical,
                            make_cars, scenario, shift, smooth)

_, _, _, CFG4 = load_v4_config()
# v3 output on scenario(), computed with the code of commit 8a3bde0 (events_v3.py unchanged since 2747b8a)
GOLDEN_V3 = "fcee97aed455b44115be75cb61365708fbe20a6ac47c3b501f310f5c1997e1b4"


def run_v4(t, lead, cars, cfg4=CFG4, floor=0.75, compare_v3=True):
    m = partial(measure_event_v4, cfg3=CFG3, cfg4=cfg4, lead_pos=1, floor=floor, compare_v3=compare_v3)
    return [pd.DataFrame(x) for x in extract_run_v2(t, lead, cars, CFG, CFG2, measure=m)]


def flags_off():
    c = copy.deepcopy(CFG4)
    c["dip_v4"]["rule"] = "R0"
    c["dip_v4"]["next_slowdown_boundary"] = False
    return c


def test_v1_v2_v3_unchanged_byte_for_byte():
    t, lead, cars = scenario()
    assert canonical(extract_run(t, lead, cars, CFG, None)) == GOLDEN_V1
    assert canonical(extract_run_v2(t, lead, cars, CFG, CFG2)) == GOLDEN_V2
    m3 = partial(measure_event_v3, cfg3=CFG3, lead_pos=1)
    assert canonical(extract_run_v2(t, lead, cars, CFG, CFG2, measure=m3)) == GOLDEN_V3


SHARED = ["position", "controller_type", "lead_start", "lead_min", "lead_depth", "foll_start",
          "foll_min", "foll_depth", "t_foll_min", "D", "no_label_reason", "scored", "foll_recovered",
          "foll_min_in_last_5s", "makridis_foll", "makridis_lead", "ciuffo_linf_foll",
          "ciuffo_linf_lead", "label_105", "label_102", "label_100", "label", "t_arr3", "t_cap",
          "foll_search_end", "foll_end_reason", "foll_still_falling", "lead_still_falling"]


def test_flags_off_reproduce_v3_exactly():
    t, lead, cars = scenario()
    m3 = partial(measure_event_v3, cfg3=CFG3, lead_pos=1)
    _, e3, p3 = (pd.DataFrame(x) for x in extract_run_v2(t, lead, cars, CFG, CFG2, measure=m3))
    _, e4, p4 = run_v4(t, lead, cars, flags_off())
    pd.testing.assert_frame_equal(p3[SHARED], p4[SHARED])
    pd.testing.assert_frame_equal(e3, e4.drop(columns=["t_next_fall"]))
    # the v3 comparison columns are v3's own values
    assert np.allclose(p4["D_v3"], p3["D"], equal_nan=True)


def test_r2_measures_the_w1_wobble_pair_in_full():
    sp = _wobble_then_fall()
    _, _, pr = run_v4(T, sp[1], make_cars(T, sp))
    p3 = pr.set_index("position").loc[3]
    assert p3["D"] == pytest.approx(11.0 / 8.0, abs=1e-3)
    assert p3["D_v3"] == pytest.approx(1.0, abs=1e-3) and p3["lower_before_cap_v3"]
    assert not p3["lower_before_cap"] and p3["foll_end_reason"] == "cap"


def _two_dips(gap_s):
    """A recovering 3 m/s dip, then a 6 m/s dip whose fall starts gap_s after the first recovery."""
    d1 = -3.0 * (smooth(T, 100.0, 4.0) - smooth(T, 106.0, 4.0))
    t2 = 110.0 + gap_s
    d2 = -6.0 * (smooth(T, t2, 4.0) - smooth(T, t2 + 6.0, 4.0))
    dev = d1 + d2
    sp = {1: V0 + dev, 2: V0 + shift(dev, 1.0, N), 3: V0 + 1.1 * shift(dev, 2.0, N)}
    return sp


def test_next_slowdown_boundary_keeps_the_second_dip_out():
    sp = _two_dips(45.0)        # second fall 45 s after recovery: separate events, inside the cap
    _, ev, pr = run_v4(T, sp[1], make_cars(T, sp))
    an = ev[ev["status"] == "analysed"]
    assert len(an) == 2                      # not merged (windows do not overlap)
    first = pr[pr["_event"] == pr["_event"].min()].set_index("position")
    assert (first["foll_end_reason"] == "next_slowdown").all()
    assert first.loc[2, "D"] == pytest.approx(1.0, abs=1e-3)       # 3 m/s dip, not the 6 m/s one
    assert first.loc[3, "D"] == pytest.approx(1.1, abs=1e-2)
    assert first.loc[2, "foll_lower_before_cap"] > 2.5            # W1 check sees the later dip
    # without the boundary the first event's follower would take the second dip
    c = copy.deepcopy(CFG4)
    c["dip_v4"]["next_slowdown_boundary"] = False
    _, _, pr2 = run_v4(T, sp[1], make_cars(T, sp), c)
    assert pr2[pr2["_event"] == pr2["_event"].min()].set_index("position").loc[2, "D"] > 1.5


def test_next_fall_index_on_stretch():
    sp = _two_dips(45.0)
    k = next_fall_index(T, sp[1], int(np.searchsorted(T, 140.0)), CFG["event"])
    assert k is not None and 145.0 < T[k] < 155.0
    assert next_fall_index(T, sp[1], int(np.searchsorted(T, 300.0)), CFG["event"]) is None


def test_dataset_floor_is_applied():
    dip = -3.0 * (smooth(T, 100.0, 6.0) - smooth(T, 110.0, 12.0))
    sp = {1: V0 + dip, 2: V0 + 0.4 * shift(dip, 1.0, N), 3: V0 + 0.4 * shift(dip, 2.0, N)}
    _, _, pr = run_v4(T, sp[1], make_cars(T, sp), floor=1.5, compare_v3=False)
    p3 = pr.set_index("position").loc[3]
    assert 0.75 <= p3["lead_depth"] < 1.5 and p3["no_label_reason"] == "leader_dip_below_floor"
    assert "D_v3" not in pr.columns


def test_held_step_r2_equals_v3_when_no_wobble():
    sp = {1: V0 + STEP, 2: V0 + shift(STEP, 1.0, N), 3: V0 + 1.05 * shift(STEP, 2.0, N)}
    _, _, pr = run_v4(T, sp[1], make_cars(T, sp))
    assert np.allclose(pr["D"], pr["D_v3"])


def test_external_split_time_blocks():
    pairs_run = pd.DataFrame({"t": np.arange(0, 1000.0, 0.1)})
    split_cfg = {"time_blocks": {"runs": ["r"], "test_fraction": 0.3, "buffer_s": 60.0}}
    f = make_split_of("r", pairs_run, split_cfg)
    cut = 0.7 * 999.9
    assert f(100.0, cut - 61.0) == "train" and f(cut + 1.0, cut + 50.0) == "test"
    assert f(cut - 30.0, cut + 10.0) == "excluded_boundary"
