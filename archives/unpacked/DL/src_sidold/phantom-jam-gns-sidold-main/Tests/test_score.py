"""score() on synthetic predictions only."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.evaluate import auroc, balanced_accuracy, event_structure, resample_rows, score

TYPES = ["human", "ACC-min", "ACC-max"]
VEHICLES = ["Tesla(Model3)", "Audi(A6)", "BMW(X5)", "Mercedes(AClass)"]


def synthetic(n_events=60, pairs_per_event=4, signal=1.0, seed=1, dead_band=0.0):
    """Events with pairs; label 1 = grows. D_hat = 1 + signal*(label-0.5)*0.2 + N(0, 0.01)."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        ctype = TYPES[e % 3]
        veh = VEHICLES[e % 4]
        for p in range(pairs_per_event):
            y = rng.integers(0, 2)
            if rng.random() < dead_band:
                y = np.nan
            rows.append({"event_id": f"e{e:03d}", "pair_id": p, "label": y, "controller_type": ctype,
                         "vehicle": veh, "setting": ctype})
    ev = pd.DataFrame(rows)
    lab = ev["label"].fillna(0.5).to_numpy()
    d = 1.0 + signal * (lab - 0.5) * 0.2 + rng.normal(0, 0.01, len(ev))
    pred = ev[["event_id", "pair_id"]].assign(D_hat=d)
    return pred, ev


def test_auroc_and_bacc_basic():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(auroc(np.array([1, 1]), np.array([0.1, 0.2])))
    assert balanced_accuracy(y, np.array([0.9, 1.1, 1.2, 0.8]), 1.0) == 0.5
    assert balanced_accuracy(y, np.array([0.9, 0.95, 1.2, 1.05]), 1.0) == 1.0


def test_perfect_and_inverted_predictions():
    pred, ev = synthetic(signal=1.0)
    res = score(pred, ev, n_boot=200)
    assert res.loc["overall", "auroc"] == 1.0
    assert res.loc["overall", "bacc"] == 1.0
    assert set(res.index) == {"overall", *TYPES}
    inv = pred.assign(D_hat=2.0 - pred["D_hat"])
    assert score(inv, ev, n_boot=50).loc["overall", "auroc"] == 0.0


def test_uninformative_predictions_near_half():
    pred, ev = synthetic(n_events=300, signal=0.0, seed=3)
    res = score(pred, ev, n_boot=300)
    r = res.loc["overall"]
    assert 0.4 < r["auroc"] < 0.6
    assert r["auroc_lo"] < 0.5 < r["auroc_hi"]
    assert r["auroc_lo"] <= r["auroc"] <= r["auroc_hi"]


def test_threshold_is_configurable():
    pred, ev = synthetic(signal=1.0)
    # every D_hat lies within 1 +/- 0.15, so a threshold of 2 predicts "dies" everywhere
    assert score(pred, ev, threshold=2.0, n_boot=20).loc["overall", "bacc"] == 0.5
    assert score(pred, ev, threshold=1.0, n_boot=20).loc["overall", "bacc"] == 1.0


def test_dead_band_excluded_and_counted():
    pred, ev = synthetic(dead_band=0.3, seed=5)
    res = score(pred, ev, n_boot=20)
    assert res.loc["overall", "n_excluded"] == ev["label"].isna().sum()
    assert res.loc["overall", "n_pairs"] == ev["label"].notna().sum()
    assert res.loc[TYPES, "n_excluded"].sum() == res.loc["overall", "n_excluded"]


def test_pairs_of_one_event_move_together():
    _, ev = synthetic(n_events=40, pairs_per_event=4)
    ev = ev.iloc[:-3]  # uneven event sizes
    rows, strata = event_structure(ev, ["vehicle", "setting"])
    sizes = np.array([len(r) for r in rows])
    event_of_row = np.empty(len(ev), dtype=int)
    for e, r in enumerate(rows):
        event_of_row[r] = e
    rng = np.random.default_rng(0)
    for _ in range(200):
        idx, chosen = resample_rows(rows, strata, rng)
        row_mult = np.bincount(idx, minlength=len(ev))
        ev_mult = np.bincount(chosen, minlength=len(rows))
        # every row appears exactly as often as its event was drawn
        assert np.array_equal(row_mult, ev_mult[event_of_row])
        assert len(idx) == (ev_mult * sizes).sum()


def test_resample_stays_within_strata():
    _, ev = synthetic(n_events=48)
    rows, strata = event_structure(ev, ["vehicle", "setting"])
    rng = np.random.default_rng(1)
    for _ in range(100):
        _, chosen = resample_rows(rows, strata, rng)
        for s in np.unique(strata):
            assert (strata[chosen] == s).sum() == (strata == s).sum()


def test_reproducible_with_seed():
    pred, ev = synthetic(signal=0.3, seed=7)
    a = score(pred, ev, n_boot=100, seed=11)
    b = score(pred, ev, n_boot=100, seed=11)
    pd.testing.assert_frame_equal(a, b)


def test_input_checks():
    pred, ev = synthetic()
    with pytest.raises(ValueError, match="no prediction"):
        score(pred.iloc[:-1], ev, n_boot=5)
    bad = ev.copy()
    bad.loc[0, "controller_type"] = "ACC-max" if bad.loc[0, "controller_type"] != "ACC-max" else "human"
    with pytest.raises(ValueError, match="mixes controller types"):
        score(pred, bad, n_boot=5)
    with pytest.raises(KeyError):
        score(pred.drop(columns="D_hat"), ev, n_boot=5)
