"""phantomjam.closed_loop (EXPLORATORY closed-loop error) on synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from phantomjam import closed_loop as cl
from phantomjam.idm import IDMParameters, idm_acceleration

DT = 0.1
IDM = IDMParameters(v0_mps=30.0, T_s=1.4, s0_m=2.0, a_mps2=1.2, b_mps2=1.8)


def chunk(chunk_id, n, ctype="ACC-min", v=20.0, gap=30.0, t0=0.0, break_at=None, v_lead=None):
    t = np.round(t0 + np.arange(n) * DT, 1)
    if break_at is not None:
        t[break_at:] += 1.0                       # a hole in the 0.1 s grid
    vl = np.full(n, v) if v_lead is None else v_lead
    x_lead = 100.0 + np.concatenate([[0.0], np.cumsum(vl[1:] * DT)])
    return pd.DataFrame({"run_id": "r", "chunk_id": chunk_id, "controller_type": ctype, "t": t,
                         "v": np.full(n, v), "v_lead": vl, "x_lead": x_lead, "gap": np.full(n, gap)})


def windows_from(frames, labels):
    pairs = pd.concat(frames, ignore_index=True)
    split = pd.Series(np.concatenate([[lab] * len(f) for f, lab in zip(frames, labels)]), index=pairs.index)
    return cl.make_windows(pairs, split)


def test_windows_are_non_overlapping_600_samples_from_test_chunks_only():
    w = windows_from([chunk("a", 1250), chunk("b", 700, break_at=300), chunk("c", 900, ctype="human"),
                      chunk("d", 1300)], ["test", "test", "test", "train"])
    acc, hum = w["ACC-min"], w["human"]
    assert len(acc) == 2 and list(acc.chunk_id) == ["a", "a"]       # b is cut into 300 + 400 samples
    assert acc.v.shape == (2, 600)
    assert acc.t0.tolist() == [0.0, 60.0]                             # samples 0..599 and 600..1199
    assert len(hum) == 1 and len(w["ACC-max"]) == 0


def test_exact_model_gives_zero_error_and_no_collision():
    w = windows_from([chunk("a", 600)], ["test"])["ACC-min"]
    v, g = cl.simulate(lambda gap, speed, dv: np.zeros_like(gap), w)
    m = cl.window_metrics(v, g, w)
    assert m["gap_rmse"][0] == pytest.approx(0.0, abs=1e-9)
    assert m["speed_rmse"][0] == 0.0
    assert m["collision"][0] == 0.0 and m["completed"][0] == 1.0


def test_collision_when_the_leader_stops_and_the_follower_does_not_brake():
    vl = np.concatenate([np.full(100, 20.0), np.zeros(500)])
    w = windows_from([chunk("a", 600, v_lead=vl)], ["test"])["ACC-min"]
    v, g = cl.simulate(lambda gap, speed, dv: np.zeros_like(gap), w)
    m = cl.window_metrics(v, g, w)
    assert m["collision"][0] == 1.0 and m["completed"][0] == 1.0
    assert m["gap_rmse"][0] > 1.0


def test_non_finite_window_is_not_completed_and_left_out_of_rmse():
    w = windows_from([chunk("a", 600), chunk("b", 600)], ["test", "test"])["ACC-min"]
    v, g = cl.simulate(lambda gap, speed, dv: np.where(np.arange(len(gap)) == 1, np.nan, 0.0), w)
    m = cl.window_metrics(v, g, w)
    assert m["completed"].tolist() == [1.0, 0.0]
    assert np.isnan(m["gap_rmse"][1])
    s = cl.summarise({k: a[None, :] for k, a in m.items()}, np.array(["ACC-min"] * 2), np.array(["a", "b"]),
                     n_boot=50)
    row = s.set_index("group").loc["ACC-min"]
    assert row["completed"] == 0.5 and row["gap_rmse"] == pytest.approx(0.0, abs=1e-9)


def test_idm_batch_equals_scalar_idm():
    rng = np.random.default_rng(0)
    gap, speed, dv = rng.uniform(-2, 60, 200), rng.uniform(-1, 35, 200), rng.uniform(-5, 5, 200)
    f = cl.idm_batch(IDM)(gap, speed, dv)
    ref = np.array([idm_acceleration(a, b, c, IDM) for a, b, c in zip(gap, speed, dv)])
    np.testing.assert_allclose(f, ref, rtol=1e-13, atol=1e-12)


def test_ar1_noise_is_stationary_reproducible_and_per_stream():
    a = cl.ar1_noise(3, 599, 0.98, 0.04, seed=0, type_index=1)
    b = cl.ar1_noise(3, 599, 0.98, 0.04, seed=0, type_index=1)
    c = cl.ar1_noise(3, 599, 0.98, 0.04, seed=0, type_index=2)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    big = cl.ar1_noise(400, 50, 0.98, 0.04, seed=1, type_index=0)
    assert big[:, 0].std() == pytest.approx(0.04 / np.sqrt(1 - 0.98 ** 2), rel=0.15)


def test_summarise_pools_types_and_resamples_chunks():
    m = {"gap_rmse": np.array([[1.0, 1.0, 3.0]]), "speed_rmse": np.array([[0.1, 0.1, 0.3]]),
         "collision": np.array([[0.0, 0.0, 1.0]]), "completed": np.ones((1, 3))}
    s = cl.summarise(m, np.array(["human", "human", "ACC-min"]), np.array(["h1", "h2", "m1"]), n_boot=200)
    s = s.set_index("group")
    assert s.loc["human", "gap_rmse"] == 1.0 and s.loc["human", "gap_rmse_lo"] == 1.0
    assert s.loc["pooled", "n_windows"] == 3 and s.loc["pooled", "gap_rmse"] == pytest.approx(5 / 3)
    assert s.loc["pooled", "collision"] == pytest.approx(1 / 3)
    # two seeds: the metric of each seed, then the mean over seeds
    m2 = {k: np.vstack([v, v + (1.0 if k == "gap_rmse" else 0.0)]) for k, v in m.items()}
    s2 = cl.summarise(m2, np.array(["human", "human", "ACC-min"]), np.array(["h1", "h2", "m1"]), n_boot=10)
    assert s2.set_index("group").loc["human", "gap_rmse"] == pytest.approx(1.5)
