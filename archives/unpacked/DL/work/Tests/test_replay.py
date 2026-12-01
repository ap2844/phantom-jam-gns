import numpy as np
import pandas as pd
import pytest
import torch
from phantomjam.replay import replay_events, measured_prediction, event_series
from phantomjam.assess import fit_simple_baselines, predict_simple_baselines, score_available
from phantomjam.learn_data import learning_splits


class ConstantAcceleration(torch.nn.Module):
    def __init__(self, acceleration):
        super().__init__()
        self.acceleration = acceleration
    def forward(self, x, c):
        return torch.full_like(x[:, 0], self.acceleration)


def fixture():
    t = np.round(np.arange(101)*.1, 1)
    pairs = pd.DataFrame({"run_id":"r", "position":2, "t":t, "v_lead":10.,
                          "x_lead":t*10, "v":10., "gap":20., "chunk_id":"c"})
    event = {"run_id":"r", "position":2, "event_id":"e", "pair_id":2,
             "controller_type":"ACC-min", "window_start":0., "t_fall":5.,
             "t_arr3":6., "foll_search_end":10., "lead_depth":2.}
    return pairs, pd.DataFrame([event])


def test_semimplicit_replay_and_anchoring():
    pairs, events = fixture()
    pred, trajectories = replay_events(ConstantAcceleration(-1.), pairs, events, return_trajectories=True)
    q = trajectories[0]
    # v decreases by .1 before position is updated, hence gap rises by .01 after first step.
    assert q["predicted_v"][1] == pytest.approx(9.9, abs=1e-5)
    assert q["predicted_gap"][1] == pytest.approx(20.01, abs=1e-4)
    assert q["predicted_v"][-1] == pytest.approx(0, abs=2e-5)
    # Predicted pre-fall mean, not recorded start or point initialization.
    expected = (np.mean(q["predicted_v"][:50])-min(q["predicted_v"][50:]))/2
    assert pred.D_hat.iloc[0] == pytest.approx(expected)
    assert not pred.failed.iloc[0] and pred.still_falling.iloc[0]


def test_speed_floor_collision_retained_and_deterministic():
    pairs, events = fixture()
    a, tr = replay_events(ConstantAcceleration(10), pairs, events, return_trajectories=True)
    b = replay_events(ConstantAcceleration(10), pairs, events)
    pd.testing.assert_frame_equal(a, b)
    assert a.non_positive_gap.iloc[0] and not a.failed.iloc[0]
    assert np.isfinite(a.D_hat.iloc[0])
    _, tr = replay_events(ConstantAcceleration(-100), pairs, events, return_trajectories=True)
    assert min(tr[0]["predicted_v"]) == 0


def test_replay_missing_record_not_interpolated_or_dropped():
    pairs, events = fixture()
    result = replay_events(ConstantAcceleration(0), pairs.drop(index=70), events)
    assert len(result) == 1 and result.failed.iloc[0] and np.isnan(result.D_hat.iloc[0])


def test_recorded_end_excludes_later_deeper_dip():
    pairs, events = fixture()
    t = pairs.t.to_numpy()
    v = np.full(len(t), 10.)
    v[60] = 8
    v[90] = 0
    ev = events.iloc[0].copy()
    ev.foll_search_end = 8.
    frame = event_series(pairs, ev)
    d, _ = measured_prediction(v[:len(frame)], t[:len(frame)], ev)
    assert d == pytest.approx(1.)


def test_simple_baselines_training_labels_only():
    events = pd.DataFrame({"event_id":["a","b","c","d","test"], "pair_id":[2]*5,
                           "split":["train"]*4+["test"], "scored":[True]*5,
                           "label":[1,1,0,0,0], "controller_type":["ACC-min"]*5,
                           "h_prefall":[1.,1.2,2.,2.2,.5]})
    fitted = fit_simple_baselines(events)
    assert fitted["h_star"] == pytest.approx(1.6)
    assert fitted["type_shares"]["ACC-min"] == .5
    p = predict_simple_baselines(events, fitted)
    assert p["baseline2_short_gap"].D_hat.iloc[-1] == pytest.approx(3.2)


def test_failure_score_does_not_silently_use_complete_cases():
    ev = pd.DataFrame({"event_id":["a","b"],"pair_id":[2,2],"D":[1.,1.2],"scored":[True,True]})
    pred = pd.DataFrame({"event_id":["a","b"],"pair_id":[2,2],"D_hat":[1.,np.nan]})
    summary, score = score_available(pred, ev)
    assert score is None and summary["n_missing_or_nonfinite"] == 1


def test_validation_blocks_preserve_test_and_chunk_isolation():
    runs = {"2019-07-04_platoon3":"human", "2019-07-04_platoon4":"ACC-max",
            "2019-07-04_platoon8":"ACC-min", "2019-07-04_platoon9":"ACC-min",
            "2019-07-04_platoon10":"human", "2019-07-05_platoon1":"ACC-min"}
    rows = []
    for run, typ in runs.items():
        for chunk in range(30):
            for t in (chunk*60., chunk*60.+59.9):
                rows.append({"run_id":run, "controller_type":typ, "t":t,
                             "chunk_id":f"{run}-{chunk}"})
    frame = pd.DataFrame(rows)
    result = learning_splits(frame)
    assert result.groupby("chunk_id").split.nunique().max() == 1
    assert result.loc[result.registered_split == "test", "split"].eq("test").all()
    for typ in ("human", "ACC-max"):
        tr = result[(result.controller_type == typ) & (result.split == "train")]
        va = result[(result.controller_type == typ) & (result.split == "val")]
        assert len(tr) and len(va)
        assert tr.t.max() <= va.t.min()-60
    assert result.loc[result.registered_split == "val", "split"].eq("val").all()
