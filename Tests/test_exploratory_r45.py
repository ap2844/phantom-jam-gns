"""phantomjam.exploratory_r45 (EXPLORATORY R4 and R5) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.exploratory_r45 import DEFINITIONS, labelled_pairs, margin_ordering, median_bootstrap


def events():
    rows = []
    for e, (ctype, ds) in enumerate([("human", [0.8, 0.9]), ("human", [0.7, 0.85]), ("human", [0.95]),
                                     ("ACC-min", [1.2, 1.3]), ("ACC-min", [1.25, 1.4]), ("ACC-min", [1.1]),
                                     ("ACC-max", [1.0, 1.05]), ("ACC-max", [0.98])]):
        for k, d in enumerate(ds):
            rows.append({"event_id": f"e{e}", "pair_id": k + 2, "controller_type": ctype, "D": d,
                         "scored": True, "label": 1.0 if d > 1.05 else (0.0 if d < 0.95 else np.nan),
                         "vehicle": "car", "setting": ctype.split("-")[-1]})
    rows.append({"event_id": "e9", "pair_id": 2, "controller_type": "human", "D": np.nan, "scored": False,
                 "label": np.nan, "vehicle": "car", "setting": "human"})
    return pd.DataFrame(rows)


def test_labelled_pairs_readings():
    ev = events()
    assert len(labelled_pairs(ev)) == 13                 # the unscored pair without D is out
    strict = labelled_pairs(ev, "labelled_1.05")
    assert strict["label"].notna().all() and len(strict) == 9   # dead-band pairs out


def test_median_bootstrap_estimates_and_intervals():
    res = median_bootstrap(labelled_pairs(events()), n_boot=300, seed=0).set_index("quantity")
    assert res.loc["median D, human", "estimate"] == pytest.approx(0.85)
    assert res.loc["median D, ACC-min", "estimate"] == pytest.approx(1.25)
    d = res.loc["median D difference, human minus ACC-min"]
    assert d["estimate"] == pytest.approx(-0.4)
    assert d["lo"] <= d["estimate"] <= d["hi"] and d["hi"] < 0
    assert res.loc["median D, ACC-max", "n_events"] == 2
    again = median_bootstrap(labelled_pairs(events()), n_boot=300, seed=0).set_index("quantity")
    pd.testing.assert_frame_equal(res, again)


def test_margin_ordering_counts_only_bins_where_both_acc_types_have_an_equilibrium():
    cur = pd.DataFrame([
        {"type": "ACC-min", "seed": 0, "speed_bin": "10-12", "s_e": 20.0, "m": -0.10},
        {"type": "ACC-max", "seed": 0, "speed_bin": "10-12", "s_e": 30.0, "m": -0.01},
        {"type": "ACC-min", "seed": 0, "speed_bin": "12-14", "s_e": 22.0, "m": -0.02},
        {"type": "ACC-max", "seed": 0, "speed_bin": "12-14", "s_e": "no equilibrium in band", "m": np.nan},
        {"type": "ACC-min", "seed": 1, "speed_bin": "10-12", "s_e": 21.0, "m": 0.01},
        {"type": "ACC-max", "seed": 1, "speed_bin": "10-12", "s_e": 31.0, "m": -0.01},
        {"type": "human", "seed": 0, "speed_bin": "10-12", "s_e": 40.0, "m": -0.5},
    ])
    cases, s = margin_ordering(cur)
    assert s["cases"] == 2 and s["min_below_max"] == 1 and s["share"] == 0.5
    assert s["speed_bins"] == ["10-12"] and s["seeds"] == [0, 1]
    assert len(cases) == 2


def test_definitions_are_the_proposed_text():
    assert DEFINITIONS["R5"].startswith("R5 human vs ACC: median measured D per type")
    assert "share of bin x seed cases with m(ACC-min) < m(ACC-max)" in DEFINITIONS["R4"]
    assert "Intervals by resampling chunks within type, seed 0, 1000 resamples." in DEFINITIONS["closed_loop"]
