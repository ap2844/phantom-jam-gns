"""Converter helpers for the external datasets (phantomjam.load_external), synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.load_campaign import controller_types, read_generic
from phantomjam.load_external import (fill_short, gps_week_date, gps_week_key, signed_gap, upsample,
                                      write_generic)


def test_gps_week_time_string():
    k = gps_week_key("2133:270080.500")          # week 2133, Tuesday, 70080.5 s
    assert k == round((2133 * 7 * 86400 + 2 * 86400 + 70080.5) * 10)
    assert gps_week_date("2133:270080.500") == "2020-11-24"
    assert gps_week_date("2132:360375.300") == "2020-11-18"
    assert gps_week_key("2133:186399.9") + 1 == gps_week_key("2133:200000.0")   # day rollover


def test_upsample_only_between_samples_exactly_one_step_apart():
    k = np.array([0, 10, 20, 40])
    k2, v = upsample(k, {"v": np.array([0.0, 1.0, 3.0, 5.0])}, 10)
    assert list(k2[:21]) == list(range(21))
    assert v["v"][5] == pytest.approx(0.5) and v["v"][15] == pytest.approx(2.0)
    assert 30 not in k2 and k2[-1] == 40                        # no fill across the 2 s gap


def test_signed_gap_sign_and_length():
    t = np.arange(100) * 0.1
    xa = 20.0 * t + 30.0
    xb = 20.0 * t
    g = signed_gap(xa, np.zeros(100), xb, np.zeros(100), 4.5)
    assert np.allclose(g, 25.5)
    g = signed_gap(xb, np.zeros(100), xa, np.zeros(100), 4.5)  # follower ahead of its "leader"
    assert np.allclose(g, -34.5)


def test_fill_short_runs_only():
    a = np.array([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0, np.nan])
    b, n = fill_short(a, 3)
    assert b[1] == pytest.approx(2.0) and n == 1
    assert np.isnan(b[3:7]).all() and np.isnan(b[-1])          # 4-sample run and trailing gap stay


def test_generic_roundtrip_and_cacc_type(tmp_path):
    t = np.arange(50) * 0.1
    sp = {1: np.full(50, 20.0), 2: np.full(50, 19.9)}
    f = tmp_path / "run.csv"
    write_generic(f, "2016-07-28", ["BLACK", "WHITE"], "1", "min", {"Mode": "CACC"}, t, sp,
                  {1: np.full(50, 25.0)}, {1: np.full(50, "ACC", object), 2: np.full(50, "CACC", object)})
    meta, df = read_generic(f)
    assert meta["date"] == "2016-07-28" and meta["vehicle_order"] == ["BLACK", "WHITE"]
    assert list(df.columns) == ["Time", "Speed1", "Speed2", "IVS1", "Driver1", "Driver2"]
    ct = controller_types(df, 2, meta, "WHITE", "run", {"setting_map": {"min": "min"}})
    assert set(ct) == {"CACC"}
    ct1 = controller_types(df.assign(Driver2="ACC"), 2, meta, "WHITE", "run",
                           {"setting_map": {"min": "min"}})
    assert set(ct1) == {"ACC-min"}
