"""Canonical numpy replay: known answers on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.stage0.replay_np import replay_events

DT = 0.1


def make_world(n=200, v0=20.0, gap0=30.0, vlead=20.0, types=("human", "ACC-min"), t_fall=5.0, t_arr3=10.0):
    """Two pairs (positions 2, 3) on one run, constant-speed leader; one event per controller type."""
    t = np.round(np.arange(n) * DT, 1)
    vl = np.full(n, vlead)
    xl = np.concatenate([[0.0], np.cumsum(DT * (vl[1:] + vl[:-1]) / 2)]) + 100.0
    frames = []
    for pos in (2, 3):
        x0 = xl[0] - gap0
        frames.append(pd.DataFrame({"run_id": "r", "position": pos, "t": t, "v_lead": vl, "x_lead": xl,
                                    "v": v0, "gap": gap0, "x": x0 + v0 * t}))
    pairs = pd.concat(frames, ignore_index=True)
    ev = pd.DataFrame({"event_id": ["e1", "e1"], "pair_id": [2, 3], "run_id": "r", "position": [2, 3],
                       "controller_type": list(types), "window_start": 0.0, "foll_search_end": float(t[-1]),
                       "t_fall": t_fall, "t_arr3": t_arr3, "lead_depth": 2.0})
    return pairs, ev, t


class Const:
    def __init__(self, a):
        self.a = a

    def __call__(self, x, c):
        return np.full(len(x), self.a, dtype=np.float32)


def test_constant_acceleration_closed_form():
    pairs, ev, t = make_world()
    a = -0.5
    pred = replay_events(Const(a), pairs, ev, return_trajectories=False, dtype=np.float64)
    k = np.arange(len(t))
    v = 20.0 + a * DT * k                      # always positive here (min 10.05)
    kf = 50
    start = v[:kf].mean()
    expect = (start - v.min()) / 2.0
    np.testing.assert_allclose(pred.D_hat, expect, rtol=1e-12)
    assert not pred.failed.any() and pred.still_falling.all()          # speed still falling at the end
    # gap closed form: x_k = x_0 + DT * sum_{j<=k} v_j (semi-implicit), leader at 20 m/s
    x = np.concatenate([[0.0], np.cumsum(DT * v[1:])])
    gap = 30.0 + 20.0 * DT * k - x
    exp_gap_rmse = np.sqrt(np.mean((gap - 30.0) ** 2))
    np.testing.assert_allclose(pred.gap_rmse, exp_gap_rmse, rtol=1e-9)
    np.testing.assert_allclose(pred.speed_rmse, np.sqrt(np.mean((v - 20.0) ** 2)), rtol=1e-12)


def test_speed_clamped_at_zero_and_nonpositive_gap_flag():
    pairs, ev, t = make_world(n=120)
    pred = replay_events(Const(-10.0), pairs, ev, dtype=np.float64)
    assert not pred.failed.any()
    assert pred.non_positive_gap.sum() == 0      # follower stops, leader moves away: gap grows
    pairs2, ev2, _ = make_world(n=120, vlead=0.0)   # leader stopped at 30 m; follower at 20 m/s hits it
    pred2 = replay_events(Const(0.0), pairs2, ev2, dtype=np.float64)
    assert pred2.non_positive_gap.all()          # flagged, D_hat still computed, row retained
    assert np.isfinite(pred2.D_hat).all()


def test_linear_model_matches_independent_loop():
    pairs, ev, t = make_world(n=150, v0=15.0, vlead=20.0)

    class Lin:
        def __call__(self, x, c):
            return (0.3 * x[:, 1] - 0.01 * (x[:, 2] - 15.0)).astype(x.dtype)

    pred = replay_events(Lin(), pairs, ev, dtype=np.float64)
    v, x, vs = 15.0, 100.0 - 30.0, [15.0]
    xl = 100.0
    for k in range(len(t) - 1):
        gap_k = xl - x
        a = 0.3 * (20.0 - v) - 0.01 * (v - 15.0)
        v = max(v + DT * a, 0.0)
        x += DT * v
        xl += DT * 20.0
        vs.append(v)
    vs = np.array(vs)
    start, low = vs[:50].mean(), vs[50:].min()
    np.testing.assert_allclose(pred.D_hat, (start - low) / 2.0, rtol=1e-9)
    p32 = replay_events(Lin(), pairs, ev, dtype=np.float32)
    np.testing.assert_allclose(p32.D_hat, pred.D_hat, atol=1e-4)


def test_nan_model_gives_failed_rows_not_dropped_rows():
    pairs, ev, _ = make_world()

    class Bad:
        def __call__(self, x, c):
            a = np.full(len(x), -0.2, np.float32)
            a[c == 1] = np.nan                    # ACC-min -> NaN
            return a

    pred = replay_events(Bad(), pairs, ev)
    assert len(pred) == len(ev) == 2
    bad = pred[pred.event_id.eq("e1") & pred.pair_id.eq(3)].iloc[0]
    good = pred[pred.pair_id.eq(2)].iloc[0]
    assert bad.failed and np.isnan(bad.D_hat) and bad.failure_reason == "non-finite simulated state"
    assert (not good.failed) and np.isfinite(good.D_hat)


def test_missing_boundary_is_a_retained_failure():
    pairs, ev, _ = make_world()
    ev.loc[1, "window_start"] = 0.05              # not on the recorded grid
    pred = replay_events(Const(0.0), pairs, ev)
    assert len(pred) == 2
    assert pred.loc[1, "failed"] and "boundary" in pred.loc[1, "failure_reason"] and np.isnan(pred.loc[1, "D_hat"])
    assert not pred.loc[0, "failed"]


def test_zero_acceleration_gives_zero_depth():
    pairs, ev, _ = make_world()
    pred = replay_events(Const(0.0), pairs, ev)
    np.testing.assert_allclose(pred.D_hat, 0.0, atol=1e-6)
    assert not pred.still_falling.any()
