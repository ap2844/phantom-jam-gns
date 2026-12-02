"""phantomjam.version_replay: per-version D_hat replay.

Synthetic: for v1 to v4, the recorded follower speed fed through version_depth reproduces the label D
of every pair the label code produced; the grid simulation equals idm_replay's (B3) and
idm_ar1_replay's (B4, same noise stream). Real data (skipped when absent): the recorded trajectory
reproduces the label D of every pair with a D in events.parquet, events_v2, events_v3 and events_v4.
"""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phantomjam.config import resolve
from phantomjam.events import extract_run
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v3 import measure_event_v3
from phantomjam.events_v4 import measure_event_v4
from phantomjam.idm import IDMParameters
from phantomjam.idm_ar1_replay import simulate_pair as b4_simulate_pair
from phantomjam.idm_replay import simulate_pair
from phantomjam.version_replay import (EVENT_FILES, VERSIONS, Replayer, b4_rng, idm_accel, idm_ar1_accel,
                                       rule_configs, simulate_on_grid, version_depth)

DT = 0.1
V0 = 25.0
RC = rule_configs()
IDM = IDMParameters(v0_mps=30.0, T_s=1.4, s0_m=2.0, a_mps2=1.2, b_mps2=1.8)


def smooth(t, t0, dur):
    return 0.5 * (1 - np.cos(np.pi * np.clip((t - t0) / dur, 0, 1)))


def shift(x, lag_s, n):
    lag = int(round(lag_s / DT))
    return np.concatenate([np.zeros(lag), x[: n - lag]])


def scenario():
    """A recovering dip, a held step down and a step back up; five cars with delays and gains."""
    t = np.round(np.arange(0, 600, DT), 1)
    n = len(t)
    dev = (-3.0 * (smooth(t, 50.0, 5.0) - smooth(t, 57.0, 6.0))
           - 8.0 * smooth(t, 175.0, 15.0) + 8.0 * smooth(t, 400.0, 20.0))
    rng = np.random.default_rng(1)
    speeds = {1: V0 + dev + rng.normal(0, 0.02, n)}
    gains, delays = [1.0, 1.08, 0.97, 1.12, 1.03], [0, 1.0, 1.5, 4.0, 9.0]
    cum = dev
    for p in range(2, 6):
        cum = gains[p - 1] * shift(cum, delays[p - 1], n)
        speeds[p] = V0 + cum + rng.normal(0, 0.02, n)
    pos = {p: np.concatenate([[200.0 - 30.0 * p], 200.0 - 30.0 * p + np.cumsum(speeds[p][1:] * DT)])
           for p in speeds}
    cars, x_lead = {}, {}
    for p in range(2, 6):
        cars[p] = {"v": speeds[p], "v_lead": speeds[p - 1], "gap": pos[p - 1] - pos[p],
                   "present": np.ones(n, bool), "type": np.full(n, "ACC-min", dtype=object),
                   "follower_vehicle": "car", "leader_vehicle": "car"}
        x_lead[p] = pos[p - 1]
    return t, speeds[1], cars, x_lead


def label_rows(version, t, leader_v, cars):
    cfg, cfg3, cfg4 = RC["cfg"], RC["cfg3"], RC["cfg4"]
    from phantomjam.events_v4 import load_v4_config
    _, cfg2, _, _ = load_v4_config()
    if version == "v1":
        _, events, prs = extract_run(t, leader_v, cars, cfg)
    elif version == "v2":
        _, events, prs = extract_run_v2(t, leader_v, cars, cfg, cfg2)
    elif version == "v3":
        _, events, prs = extract_run_v2(t, leader_v, cars, cfg, cfg2,
                                        measure=partial(measure_event_v3, cfg3=cfg3, lead_pos=1))
    else:
        _, events, prs = extract_run_v2(t, leader_v, cars, cfg, cfg2,
                                        measure=partial(measure_event_v4, cfg3=cfg3, cfg4=cfg4, lead_pos=1,
                                                        floor=cfg4["floor"]["min_leader_depth_mps"],
                                                        compare_v3=False))
    return [{**events[r["_event"]], **r} for r in prs]


def anchors(t, row):
    idx = {round(float(x), 1): i for i, x in enumerate(np.round(t, 1))}
    return (idx[round(row["window_start"], 1)], idx[round(row["t_fall"], 1)],
            idx[round(row["window_end"], 1)] + 1)


@pytest.mark.parametrize("version", VERSIONS)
def test_recorded_trajectory_reproduces_label_D_synthetic(version):
    t, leader_v, cars, x_lead = scenario()
    rows = [r for r in label_rows(version, t, leader_v, cars) if np.isfinite(r["D"])]
    assert len(rows) >= 4
    for r in rows:
        d = version_depth(version, t, leader_v, cars, 1, x_lead, int(r["position"]), anchors(t, r), RC)
        assert d["depth"] / r["lead_depth"] == pytest.approx(r["D"], abs=1e-12)
        assert d["depth"] == r["foll_depth"]


def test_simulation_equals_idm_replay():
    t, leader_v, cars, x_lead = scenario()
    p, a0, kf, k_end = 3, 400, 450, 1300
    pair = pd.DataFrame({"t": t, "v": cars[p]["v"], "gap": cars[p]["gap"], "x_lead": x_lead[p],
                         "v_lead": cars[p]["v_lead"]})
    ref = simulate_pair(pair, t[a0], t[kf], t[k_end], IDM)
    sim = simulate_on_grid(t, cars[p], x_lead[p], a0, k_end, idm_accel(IDM))
    assert sim["k_end"] == k_end
    assert sim["v"][kf:k_end + 1].min() == ref["simulated_min_speed"]
    assert sim["v"][k_end] == ref["simulated_end_speed"]
    assert sim["nonpositive_gaps"] == ref["nonpositive_gaps"]


def test_b4_noise_stream_equals_idm_ar1_replay():
    t, leader_v, cars, x_lead = scenario()
    p, a0, kf, k_end = 4, 400, 450, 1300
    pair = pd.DataFrame({"t": t, "v": cars[p]["v"], "gap": cars[p]["gap"], "x_lead": x_lead[p],
                         "v_lead": cars[p]["v_lead"]})
    for seed, row in ((0, 0), (7, 12)):
        ref = b4_simulate_pair(pair, t[a0], t[kf], t[k_end], IDM, 0.99, 0.05,
                               np.random.default_rng(np.random.SeedSequence([seed, row])))
        sim = simulate_on_grid(t, cars[p], x_lead[p], a0, k_end, idm_ar1_accel(IDM, 0.99, 0.05, b4_rng(seed, row)))
        assert sim["v"][kf:k_end + 1].min() == ref["simulated_min_speed"]
        assert sim["v"][k_end] == ref["simulated_end_speed"]


def test_simulation_stops_at_missing_data():
    t, leader_v, cars, x_lead = scenario()
    p = 2
    car = {**cars[p], "present": cars[p]["present"].copy()}
    car["present"][900] = False
    sim = simulate_on_grid(t, car, x_lead[p], 400, 1300, idm_accel(IDM))
    assert sim["k_end"] == 899
    assert np.isnan(sim["v"][900:1301]).all()


def test_simulated_replay_moves_the_follower():
    t, leader_v, cars, x_lead = scenario()
    rows = [r for r in label_rows("v4", t, leader_v, cars) if np.isfinite(r["D"])]
    r = rows[0]
    d = version_depth("v4", t, leader_v, cars, 1, x_lead, int(r["position"]), anchors(t, r), RC,
                      accel_fn=idm_accel(IDM))
    assert np.isfinite(d["depth"]) and d["depth"] != r["foll_depth"]


# ---------------------------------------------------------------- real data (skipped when absent)
PAIRS = Path(resolve("Data/processed/astazero/pairs.parquet"))
RAW = Path(resolve("Data/raw/astazero"))
HAVE = PAIRS.exists() and RAW.exists() and all(
    Path(resolve(f"Data/processed/astazero/{f}")).exists() for f in EVENT_FILES.values())


@pytest.fixture(scope="module")
def replayer():
    return Replayer(pd.read_parquet(PAIRS))


@pytest.mark.skipif(not HAVE, reason="local data absent (pairs, raw files or event tables)")
@pytest.mark.parametrize("version", VERSIONS)
def test_recorded_trajectory_reproduces_label_D_real(version, replayer):
    ev = pd.read_parquet(resolve(f"Data/processed/astazero/{EVENT_FILES[version]}"))
    ev = ev[ev["D"].notna()]
    assert len(ev) > 0
    worst = 0.0
    for _, r in ev.iterrows():
        d = replayer.depth(version, r)
        worst = max(worst, abs(d["depth"] / r["lead_depth"] - r["D"]))
    assert worst < 1e-12, f"{version}: max |D_rec - D| = {worst}"
