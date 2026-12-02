"""Chain-mode replay on synthetic cars (Docs/chain_mode_plan.md)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from phantomjam.chain import DT, chain_batch, group_pairs, make_batch, score_car, simulate
from phantomjam.config import repo_root
from phantomjam.idm_replay import simulate_pair


def synthetic_car(position=2, n=300, gap0=30.0, v0=20.0, x0=1000.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.round(10.0 + DT * np.arange(n), 1)
    v_lead = 20.0 - 4.0 * np.exp(-((t - 22.0) / 4.0) ** 2) + 0.01 * rng.standard_normal(n)
    x_lead = x0 + np.r_[0.0, np.cumsum(DT * v_lead[1:])]
    v = np.full(n, v0)
    return pd.DataFrame({"run_id": "r", "position": position, "t": t, "v_lead": v_lead, "x_lead": x_lead,
                         "v": v, "gap": np.full(n, gap0)})


def law(x):
    """A simple linear car-following law on [gap, dv, v]."""
    return 0.1 * (x[:, 0] - 30.0) + 0.6 * x[:, 1] - 0.05 * (x[:, 2] - 20.0)


def batch_of(frames, pred):
    return make_batch(pd.DataFrame({"i": range(len(frames))}), frames, pred)


def test_gap64_recorded_leader_is_the_registered_pair_replay():
    f = synthetic_car()
    v, gap = simulate(law, batch_of([f], [-1]), "gap64")
    ref = simulate_pair(f, window_start=10.0, t_fall=15.0, search_end=float(f.t.iloc[-1]), idm_params=None,
                        accel_fn=lambda g, s, dv: float(law(np.array([[g, dv, s]], np.float32))[0]))
    assert abs(v[0, 50:].min() - ref["simulated_min_speed"]) < 1e-9
    assert abs(v[0, -1] - ref["simulated_end_speed"]) < 1e-9


@pytest.mark.parametrize("arithmetic", ["abs32", "gap64"])
def test_integrated_leader_equals_x_lead_when_x_lead_is_the_integral(arithmetic):
    f = synthetic_car(x0=0.0)
    a = simulate(law, batch_of([f], [-1]), arithmetic)
    b = simulate(law, batch_of([f], [-1]), arithmetic, leader="integrated")
    np.testing.assert_allclose(a[0], b[0], atol=1e-3)
    np.testing.assert_allclose(a[1], b[1], atol=1e-2)


@pytest.mark.parametrize("arithmetic", ["abs32", "gap64"])
def test_chained_car_follows_the_simulated_car_ahead_not_its_own_table(arithmetic):
    first = synthetic_car(position=2, x0=500.0)
    # the second car's own table shows a leader at constant speed in another frame: it must be ignored
    second = synthetic_car(position=3, x0=9000.0, gap0=25.0, v0=19.0)
    second["v_lead"] = 33.0
    second["x_lead"] = 9000.0 + 3.3 * np.arange(len(second))
    v, gap = simulate(law, batch_of([first, second], [-1, 0]), arithmetic)
    want = 25.0 + np.cumsum(DT * (v[0, 1:].astype(float) - v[1, 1:]))
    np.testing.assert_allclose(gap[1, 1:], want, atol=2e-2 if arithmetic == "abs32" else 1e-9)
    alone = simulate(law, batch_of([first], [-1]), arithmetic)
    np.testing.assert_allclose(v[0], alone[0][0], atol=1e-6)


def test_gap_is_not_clipped():
    f = synthetic_car(gap0=1.0, v0=30.0)
    _, gap = simulate(lambda x: np.zeros(len(x)), batch_of([f], [-1]), "gap64")
    assert gap.min() < -10.0


def test_score_uses_the_simulated_start_level():
    t = np.round(DT * np.arange(200), 1)
    v = np.full(200, 25.0)
    v[60:120] = 21.0
    s = score_car(v, t, t_fall=5.0, t_arr3=8.0, lead_depth=8.0)
    assert s["depth"] == pytest.approx(4.0)
    assert s["D_hat"] == pytest.approx(0.5)


def test_chain_batch_excludes_events_without_cover():
    frames = [synthetic_car(position=p) for p in (2, 3, 4, 5)]
    short = frames[3].iloc[:200]
    rows = []
    for eid, run in (("whole", "r"), ("short", "s")):
        rows += [{"event_id": eid, "run_id": run, "position": p, "window_start": 10.0, "foll_search_end": 39.9}
                 for p in (2, 3, 4, 5)]
    pairs = pd.concat(frames + [f.assign(run_id="s") for f in frames[:3]] + [short.assign(run_id="s")])
    batch, excluded = chain_batch(group_pairs(pairs), pd.DataFrame(rows))
    assert [e["event_id"] for e in excluded] == ["short"]
    assert list(batch.pred) == [-1, 0, 1, 2]
    assert batch.leader == "integrated"


def test_chain_batch_integrates_the_recorded_platoon_leader():
    frames = [synthetic_car(position=p) for p in (2, 3, 4, 5)]
    frames[0]["x_lead"] += 0.05 * np.arange(len(frames[0]))      # table positions that disagree with v_lead
    rows = [{"event_id": "e", "run_id": "r", "position": p, "window_start": 10.0, "foll_search_end": 39.9}
            for p in (2, 3, 4, 5)]
    batch, excluded = chain_batch(group_pairs(pd.concat(frames)), pd.DataFrame(rows))
    assert not excluded
    v, gap = simulate(law, batch, "gap64")
    want = 30.0 + np.cumsum(DT * (frames[0].v_lead.to_numpy()[1:] - v[0, 1:]))
    np.testing.assert_allclose(gap[0, 1:], want, atol=1e-9)


def test_extension_models_load_without_the_mirrored_package():
    code = ("import sys; from phantomjam.ext_models import make_law; "
            "f = make_law('V-ft', 0, ['human'], ['BMW(X5)']); g = make_law('IDM-veh', 0, ['human'], ['BMW(X5)']); "
            "import numpy as np; x = np.array([[30.0, 0.0, 20.0]], np.float32); "
            "assert np.isfinite(f(x)).all() and np.isfinite(g(x)).all(); "
            "assert not [m for m in sys.modules if m.startswith('phantomjam.stage')]; "
            "import scipy.stats; assert scipy.stats.rankdata.__module__.startswith('scipy')")
    root = repo_root()
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root,
                   env={**os.environ, "PYTHONPATH": str(root / "Src")})
