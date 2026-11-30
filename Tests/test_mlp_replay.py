"""mlp_replay on synthetic data only: a known IDM replayed through the generic path must give the
same D_hat as idm_replay, and a checkpoint round trip must reproduce the torch model."""
import numpy as np
import pandas as pd
import pytest
import torch

from phantomjam.idm import IDMParameters, idm_acceleration
from phantomjam.idm_replay import replay_event_pair
from phantomjam.mlp_replay import accel_fn_from_model, load_model, replay_events
from phantomjam.monotone_mlp import MonotoneAccelerationMLP
from phantomjam.unconstrained_mlp import UnconstrainedAccelerationMLP

DT = 0.1
IDM = IDMParameters(v0_mps=30.0, T_s=1.5, s0_m=2.0, a_mps2=1.2, b_mps2=1.8)


def synthetic_pair():
    k = np.arange(0, 1200)
    t = np.round(k * DT, 1)
    v_lead = 25.0 - 4.0 * np.where((t > 20) & (t < 40), 0.5 * (1 - np.cos(2 * np.pi * (t - 20) / 20)), 0.0)
    x_lead = np.concatenate([[0.0], np.cumsum(v_lead[1:] * DT)])
    v = np.full_like(t, 24.0)
    gap = np.full_like(t, 40.0)
    pair = pd.DataFrame({"run_id": "r", "file": "f.csv", "position": 2, "controller_type": "ACC-min",
                         "t": t, "v": v, "gap": gap, "x_lead": x_lead, "v_lead": v_lead})
    ev = pd.Series({"event_id": "r_e001", "run_id": "r", "file": "f.csv", "position": 2,
                    "controller_type": "ACC-min", "window_start": 15.0, "t_fall": 20.0,
                    "foll_search_end": 100.0, "foll_start": 24.0, "lead_depth": 4.0})
    return pair, ev


def test_known_idm_through_mlp_replay_matches_idm_replay():
    pair, ev = synthetic_pair()
    d_idm, sim_idm = replay_event_pair(pair, ev, IDM)
    accel = {"ACC-min": lambda gap, speed, dv: idm_acceleration(gap, speed, dv, IDM)}
    out = replay_events(accel, pair, pd.DataFrame([ev]))
    assert out["replay_status"].iloc[0] == "ok"
    assert np.isfinite(d_idm)
    assert out["D_hat"].iloc[0] == pytest.approx(d_idm, abs=1e-12)
    assert out["nonpositive_gaps"].iloc[0] == sim_idm["nonpositive_gaps"]
    assert 0.0 < d_idm < 3.0   # the replay really moved the follower


@pytest.mark.parametrize("cls", [MonotoneAccelerationMLP, UnconstrainedAccelerationMLP])
def test_checkpoint_round_trip(tmp_path, cls):
    torch.manual_seed(0)
    mean, std = np.array([30.0, 0.0, 20.0], np.float32), np.array([10.0, 2.0, 5.0], np.float32)
    model = cls(mean, std)
    path = tmp_path / "ACC-min_seed_0.pt"
    torch.save({"model_state_dict": model.state_dict(), "input_mean": mean, "input_std": std}, path)
    loaded, _ = load_model(path)
    f = accel_fn_from_model(loaded)
    for gap, speed, dv in [(10.0, 20.0, -1.0), (40.0, 25.0, 2.0), (3.0, 5.0, 0.5)]:
        with torch.no_grad():
            ref = float(model(torch.tensor([[gap, dv, speed]]))[0])
        assert f(gap, speed, dv) == pytest.approx(ref, abs=1e-6)
