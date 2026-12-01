"""scipy shim, Subhi data helpers and IDM port, all on synthetic data."""
import math

import numpy as np
import pandas as pd
import pytest

from phantomjam.stage0 import scipy_shim as sh
from phantomjam.stage0 import subhi_data as sd
from phantomjam.stage0 import idm_check as ic


# ------------------------------------------------------------------ scipy shim
def test_savgol_reproduces_quadratic_values_and_derivative_including_edges():
    t = np.arange(40) * 0.1
    y = 3.0 + 2.0 * t - 0.7 * t ** 2
    np.testing.assert_allclose(sh.savgol_filter(y, 11, 2), y, atol=1e-11)
    d = sh.savgol_filter(y, 11, 2, deriv=1, delta=0.1)
    np.testing.assert_allclose(d, 2.0 - 1.4 * t, atol=1e-10)


def test_savgol_smooths_noise_and_keeps_length_dtype():
    r = np.random.default_rng(0)
    y = r.normal(size=100)
    out = sh.savgol_filter(y, 11, 2)
    assert out.shape == y.shape and out.dtype == np.float64 and out.std() < y.std()
    with pytest.raises(ValueError):
        sh.savgol_filter(y[:5], 11, 2)


def test_savgol_coeffs_known_values():
    # classic 5-point quadratic smoothing coefficients (-3, 12, 17, 12, -3)/35
    np.testing.assert_allclose(sh.savgol_coeffs(5, 2), np.array([-3, 12, 17, 12, -3]) / 35, atol=1e-12)


def test_rankdata_average_ties_and_nan_rejected():
    np.testing.assert_array_equal(sh.rankdata([10, 20, 20, 30, 5]), [2, 3.5, 3.5, 5, 1])
    with pytest.raises(ValueError):
        sh.rankdata([1.0, np.nan])


def test_cumulative_trapezoid_closed_form():
    t = np.arange(11) * 0.1
    out = sh.cumulative_trapezoid(2 * t, dx=0.1, initial=0.0)
    np.testing.assert_allclose(out, t ** 2, atol=1e-12)


def test_shim_installed_on_this_machine_or_real_scipy_works():
    import phantomjam.evaluate as ev  # imports scipy.stats.rankdata through the shim if scipy is blocked
    assert ev.spearman(np.arange(5.0), np.arange(5.0)[::-1]) == pytest.approx(-1.0)


# ------------------------------------------------------------------ Subhi data helpers
def _chunk_frame(n=120, run="r1", chunk="c1", ctype="human", t0=0.0, v=10.0):
    t = np.round(t0 + np.arange(n) * 0.1, 1)
    xl = 50.0 + v * (t - t0)
    return pd.DataFrame({"run_id": run, "chunk_id": chunk, "controller_type": ctype, "t": t, "v_lead": v,
                         "x_lead": xl, "x": xl - 30.0, "v": v, "gap": 30.0, "dv": 0.0, "a": 0.0})


def test_rollout_loss_zero_for_perfect_model_and_positive_for_biased():
    fr = _chunk_frame()
    chunks = sd.make_rollout_chunks(fr)
    assert len(chunks) == 1
    segs = sd.fixed_validation_segments(chunks)
    assert segs.shape == (4, 81, 5)
    zero = lambda x: np.zeros(len(x), np.float32)
    std = np.array([5.0, 1.0, 2.0], np.float32)
    assert sd.rollout_loss(zero, segs, std) == pytest.approx(0.0, abs=1e-9)
    biased = lambda x: np.full(len(x), 0.5, np.float32)
    assert sd.rollout_loss(biased, segs, std) > 0.01


def test_make_rollout_chunks_filters_short_and_irregular():
    short = _chunk_frame(n=80, chunk="short")
    gap = _chunk_frame(n=100, chunk="gap")
    gap.loc[gap.index[50:], "t"] += 0.5
    ok = _chunk_frame(n=100, chunk="ok")
    got = sd.make_rollout_chunks(pd.concat([short, gap, ok], ignore_index=True))
    assert len(got) == 1 and len(got[0]) == 100


def test_fixed_validation_segments_subsamples_with_linspace_rule():
    chunks = [sd.make_rollout_chunks(_chunk_frame(n=300, chunk=f"c{i}"))[0] for i in range(100)]
    segs = sd.fixed_validation_segments(chunks, count=256)
    assert segs.shape == (256, 81, 5)
    with pytest.raises(ValueError):
        sd.fixed_validation_segments([np.zeros((50, 5), np.float32)])


def test_carve_early_stopping_block_whole_chunks_and_buffer():
    parts = []
    for i in range(10):                      # ten 100 s chunks of one run: 0..1000 s
        f = _chunk_frame(n=1000, chunk=f"c{i}", t0=i * 100.0)
        parts.append(f)
    fr = pd.concat(parts, ignore_index=True)
    fr["_base_split"] = "train"
    early, buf = sd.carve_early_stopping_block(fr, "human", "r1")
    # cutoff = t0 + 0.85*(t1-t0), t1 = last chunk end (~999.9) -> ~849.9: chunks starting >= cutoff = c9 only
    assert set(early.chunk_id) == {"c9"}
    assert set(buf.chunk_id) == {"c7", "c8"}   # start < cutoff and end > cutoff-60 (c7 ends 799.9 > 789.9)
    assert not (set(early.index) & set(buf.index))


# ------------------------------------------------------------------ IDM port
P = {"v0_mps": 30.0, "T_s": 1.5, "s0_m": 2.0, "a_mps2": 1.0, "b_mps2": 1.5, "delta": 4.0}


def test_idm_zero_acceleration_at_equilibrium_gap():
    v = 15.0
    s_eq = (P["s0_m"] + v * P["T_s"]) / math.sqrt(1 - (v / P["v0_mps"]) ** 4)
    assert ic.idm_acc_scalar(s_eq, v, 0.0, P) == pytest.approx(0.0, abs=1e-12)
    # free road: tiny acceleration limit a*(1-(v/v0)^4)
    assert ic.idm_acc_scalar(1e9, 10.0, 0.0, P) == pytest.approx(P["a_mps2"] * (1 - (10 / 30) ** 4), rel=1e-6)
    # closing on the leader (dv<0) brakes harder than dv=0
    assert ic.idm_acc_scalar(20.0, 15.0, -3.0, P) < ic.idm_acc_scalar(20.0, 15.0, 0.0, P)


def test_vector_idm_equals_scalar_and_dtype_close():
    idm = {t: {"parameters": dict(P, v0_mps=P["v0_mps"] + i)} for i, t in enumerate(("human", "ACC-min", "ACC-max"))}
    s64, s32 = ic.IDMSystem(idm, np.float64), ic.IDMSystem(idm, np.float32)
    x = np.array([[25.0, -1.0, 14.0], [40.0, 0.5, 20.0], [5.0, -2.0, 8.0]])
    c = np.array([0, 1, 2])
    exp = [ic.idm_acc_scalar(x[i, 0], x[i, 2], x[i, 1], idm[("human", "ACC-min", "ACC-max")[i]]["parameters"]) for i in range(3)]
    np.testing.assert_allclose(s64(x, c), exp, rtol=1e-12)
    np.testing.assert_allclose(s32(x, c), exp, rtol=2e-5)


def test_gap_floor_prevents_division_by_zero():
    assert np.isfinite(ic.idm_acc_scalar(0.0, 10.0, 0.0, P)) and np.isfinite(ic.idm_acc_scalar(-5.0, 10.0, 0.0, P))


def test_ar1_conventions_stationary_vs_innovation():
    ar1 = {t: {"rho": 0.99, "sigma": 0.05} for t in ("human", "ACC-min", "ACC-max")}
    rows = ic.ar1_conventions(ar1)
    r = rows[0]
    assert r["subhi_stationary_sd"] == pytest.approx(0.05 / math.sqrt(1 - 0.99 ** 2))
    assert r["if_subhi_sigma_fed_to_canonical_replay_as_stationary_effective_innovation"] == pytest.approx(
        0.05 * math.sqrt(1 - 0.99 ** 2))


def test_subhi_simulate_pair_gap_updates_agree_for_constant_leader_and_differ_otherwise():
    n = 60
    t = np.round(np.arange(n) * 0.1, 1)
    vl = np.full(n, 20.0)
    vl[30:] = 15.0
    xl = np.concatenate([[0.0], np.cumsum(0.1 * (vl[1:] + vl[:-1]) / 2)]) + 100.0
    pair = pd.DataFrame({"t": t, "v": 20.0, "gap": 30.0, "x_lead": xl, "v_lead": vl})
    a = ic.subhi_simulate_pair(pair, 0.0, 2.0, float(t[-1]), P, foll_start=20.0)
    b = ic.subhi_simulate_pair(pair, 0.0, 2.0, float(t[-1]), P, foll_start=20.0, gap_update="next_leader_speed")
    assert np.abs(a["gap"] - b["gap"]).max() > 0.01          # leader speed change makes the two updates differ
    pair2 = pair.assign(v_lead=20.0, x_lead=100.0 + 20.0 * t)
    c = ic.subhi_simulate_pair(pair2, 0.0, 2.0, float(t[-1]), P, foll_start=20.0)
    d = ic.subhi_simulate_pair(pair2, 0.0, 2.0, float(t[-1]), P, foll_start=20.0, gap_update="next_leader_speed")
    np.testing.assert_allclose(c["gap"], d["gap"], atol=1e-10)
