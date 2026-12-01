"""A3 scoring (amended analysis) on synthetic event tables (no real data)."""
import numpy as np
import pandas as pd
import pytest

from phantomjam.evaluate import pass1_v2, score_v2, spearman


def table(n_events=30, seed=0, die_every=3):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        for p in (2, 3, 4, 5):
            D = 1.0 + rng.normal(0.1, 0.1) - (0.3 if e % die_every == 0 else 0.0)
            lab = 1.0 if D > 1.05 else (0.0 if D < 0.95 else np.nan)
            rows.append({"event_id": f"e{e:02d}", "pair_id": p, "D": D, "label": lab,
                         "scored": True, "controller_type": "ACC-min", "vehicle": "car",
                         "setting": "min"})
    return pd.DataFrame(rows)


def test_spearman_basic():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4]))


def test_perfect_and_constant_predictor():
    ev = table()
    perfect = ev[["event_id", "pair_id"]].assign(D_hat=ev["D"])
    r = score_v2(perfect, ev, n_boot=200).loc["overall"]
    assert r["spearman"] == pytest.approx(1.0) and r["spearman_lo"] == pytest.approx(1.0)
    assert r["mae"] == pytest.approx(0.0)
    assert r["n_pairs"] == len(ev)                       # dead band included
    assert r["auroc_reported"] and r["auroc"] == pytest.approx(1.0)
    const = ev[["event_id", "pair_id"]].assign(D_hat=1.5)
    c = score_v2(const, ev, n_boot=50).loc["overall"]
    assert np.isnan(c["spearman"])
    assert c["mae"] == pytest.approx(np.mean(np.abs(1.5 - ev["D"])))


def test_unscored_and_missing_D_are_left_out_and_missing_prediction_raises():
    ev = table()
    ev.loc[0, "scored"] = False
    ev.loc[1, "D"] = np.nan
    pred = ev[["event_id", "pair_id"]].assign(D_hat=ev["D"].fillna(1.0))
    r = score_v2(pred, ev, n_boot=20).loc["overall"]
    assert r["n_pairs"] == len(ev) - 2
    with pytest.raises(ValueError):
        score_v2(pred.iloc[3:], ev, n_boot=20)


def test_auroc_only_where_small_type_rule_met():
    ev = table(n_events=8, die_every=100)              # no dying pair
    pred = ev[["event_id", "pair_id"]].assign(D_hat=ev["D"])
    r = score_v2(pred, ev, n_boot=20).loc["overall"]
    assert not r["auroc_reported"] and np.isnan(r["auroc"])


def test_pass1_v2_rule():
    m = pd.Series({"spearman": 0.5, "spearman_lo": 0.2})
    b = {"b2": pd.Series({"spearman": 0.3}), "b3": pd.Series({"spearman": 0.4})}
    assert pass1_v2(m, b)["passed"] is True
    assert pass1_v2(pd.Series({"spearman": 0.35, "spearman_lo": 0.2}), b)["passed"] is False
    assert pass1_v2(pd.Series({"spearman": 0.5, "spearman_lo": -0.1}), b)["passed"] is False
    out = pass1_v2(m, {**b, "b1": pd.Series({"spearman": np.nan})})
    assert out["passed"] is None and "b1" in out["reason"]


def test_scoring_units_for_mixed_type_events():
    ev = table()
    ev["unit_id"] = ev["event_id"]
    mixed = ev["event_id"] == "e01"
    ev.loc[mixed & (ev["pair_id"] >= 4), "controller_type"] = "human"
    ev.loc[mixed, "unit_id"] = "e01_" + ev.loc[mixed, "controller_type"]
    pred = ev[["event_id", "pair_id"]].assign(D_hat=ev["D"])
    with pytest.raises(ValueError):
        score_v2(pred, ev, n_boot=20)
    r = score_v2(pred, ev, n_boot=50, unit_col="unit_id")
    assert r.loc["overall", "n_units"] == ev["event_id"].nunique() + 1
    assert r.loc["overall", "spearman"] == pytest.approx(1.0)
