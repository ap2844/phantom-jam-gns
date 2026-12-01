import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401  (installs the scipy shim first)
from phantomjam.evaluate import spearman
from phantomjam.stage0 import compare as cp


def make_events(n_events=12, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        typ = ("human", "ACC-min")[e % 2]
        veh = ("Audi", "BMW", "Tesla")[e % 3]
        for pos in (2, 3, 4):
            D = float(r.uniform(0.4, 1.4))
            rows.append({"event_id": f"e{e}", "pair_id": pos, "controller_type": typ, "vehicle": veh,
                         "setting": "none" if typ == "human" else "min", "split": "test", "scored": True,
                         "D": D, "label": float(D > 1.05)})
    return pd.DataFrame(rows)


def preds_from(ev, noise, seed=1):
    r = np.random.default_rng(seed)
    out = ev[["event_id", "pair_id"]].copy()
    out["D_hat"] = ev.D.to_numpy() + r.normal(0, noise, len(ev))
    out["failed"] = False
    out["failure_reason"] = ""
    return out


def test_completeness_and_unavailable_score_with_complete_case_sensitivity():
    ev = make_events()
    p = preds_from(ev, 0.05)
    p.loc[3, "D_hat"] = np.nan
    p.loc[3, "failed"] = True
    p.loc[3, "failure_reason"] = "non-finite simulated state"
    comp = cp.completeness(p, ev)
    assert comp["overall"]["n_required"] == 36 and comp["overall"]["n_finite"] == 35
    assert comp["overall"]["n_failed"] == 1 and comp["overall"]["n_nonfinite"] == 1
    summary, tab = cp.score_available(p, ev, n_boot=20)
    assert not summary["available"] and tab is None and summary["n_missing_or_nonfinite"] == 1
    rows = cp.table_rows("m", p, ev, n_boot=20)
    pooled = [r for r in rows if r["group"] == "overall"][0]
    assert pooled["score_status"].startswith("UNAVAILABLE")
    assert np.isnan(pooled["spearman"]) and np.isfinite(pooled["complete_case_spearman"])


def test_missing_rows_count_as_missing_not_dropped():
    ev = make_events()
    p = preds_from(ev, 0.05).iloc[:-4]
    comp = cp.completeness(p, ev)["overall"]
    assert comp["n_required"] == 36 and comp["n_missing_row"] == 4 and comp["n_finite"] == 32
    assert not cp.score_available(p, ev, 10)[0]["available"]


def test_available_score_matches_independent_spearman():
    ev = make_events()
    p = preds_from(ev, 0.05)
    summary, tab = cp.score_available(p, ev, n_boot=50)
    assert summary["available"]
    assert tab.loc["overall", "spearman"] == pytest.approx(spearman(p.D_hat.to_numpy(), ev.D.to_numpy()))
    assert tab.loc["overall", "mae"] == pytest.approx(np.mean(np.abs(p.D_hat - ev.D)))


def test_strict_join_fails_loudly():
    ev = make_events()
    a, b = preds_from(ev, 0.05, 1), preds_from(ev, 0.2, 2)
    with pytest.raises(cp.PairedKeyError, match="missing"):
        cp.strict_join(ev, a.iloc[:-1], b, "a", "b")
    with pytest.raises(cp.PairedKeyError, match="outside the required set"):
        extra = pd.concat([b, pd.DataFrame({"event_id": ["zz"], "pair_id": [2], "D_hat": [1.0]})])
        cp.strict_join(ev, a, extra, "a", "b")
    bad = b.copy()
    bad.loc[0, "D_hat"] = np.inf
    with pytest.raises(cp.PairedKeyError, match="non-finite"):
        cp.strict_join(ev, a, bad, "a", "b")
    with pytest.raises(cp.PairedKeyError, match="duplicate"):
        cp.strict_join(ev, pd.concat([a, a.iloc[:1]]), b, "a", "b")


def test_paired_bootstrap_identical_predictors_give_zero_difference():
    ev = make_events()
    a = preds_from(ev, 0.1)
    res = cp.paired_bootstrap(ev, a, a.copy(), "a", "a2", n_boot=100)
    g = res["groups"]["overall"]
    assert g["spearman_diff"] == 0 and g["mae_diff"] == 0
    assert g["spearman_diff_lo"] == 0 and g["spearman_diff_hi"] == 0 and g["spearman_diff_n_boot_valid"] == 100
    assert set(res["groups"]) == {"overall", "human", "ACC-min"}


def test_paired_bootstrap_detects_better_predictor_and_is_deterministic():
    ev = make_events(30)
    good, bad = preds_from(ev, 0.02, 1), preds_from(ev, 0.6, 2)
    r1 = cp.paired_bootstrap(ev, good, bad, "good", "bad", n_boot=200)
    r2 = cp.paired_bootstrap(ev, good, bad, "good", "bad", n_boot=200)
    g = r1["groups"]["overall"]
    assert g["spearman_diff"] > 0.3 and g["spearman_diff_lo"] > 0
    assert g["mae_diff"] < 0 and g["mae_diff_hi"] < 0
    assert r1 == r2
    assert g["n_pairs"] == 90 and g["n_events"] == 30


def test_cf_loader_blocked_then_loaded(tmp_path, monkeypatch):
    from phantomjam.stage0 import comparators as cm
    ev = make_events()
    monkeypatch.setattr(cm, "CF_PATH", tmp_path / "cf_baseline_predictions.json")
    df, info = cm.load_cf_baseline(ev)
    assert df is None and info["status"] == "BLOCKED"
    assert info["copy_from_hpc"].endswith("Results/runs/baseline5_cf_stability_mlp/predictions.json")
    preds_from(ev, 0.1)[["event_id", "pair_id", "D_hat"]].to_json(cm.CF_PATH, orient="records")
    df, info = cm.load_cf_baseline(ev)
    assert info["status"] == "LOADED" and len(df) == len(ev)
    res = cp.paired_bootstrap(ev, preds_from(ev, 0.02), df, "m", "cf", n_boot=20)
    assert res["groups"]["overall"]["n_pairs"] == len(ev)


def test_simple_baselines_refit_known_answer():
    from phantomjam.stage0 import comparators as cm
    r = np.random.default_rng(0)
    rows = []
    for e in range(20):
        typ = ("human", "ACC-min")[e % 2]
        h = float(r.uniform(0.5, 2.5))
        lab = float(h < 1.2)                      # short headway grows
        rows.append({"event_id": f"t{e}", "pair_id": 2, "controller_type": typ, "split": "train", "scored": True,
                     "label": lab, "h_prefall": h, "D": 1.0})
    ev = pd.DataFrame(rows)
    fit = cm.fit_simple_baselines(ev)
    assert 1.1 < fit["h_star"] < 1.3 and fit["cut_train_balanced_accuracy"] == 1.0
    p = cm.predict_simple_baselines(ev, fit)
    assert (p["baseline2_short_gap"].D_hat > 1).tolist() == (ev.h_prefall < fit["h_star"]).tolist()
    assert p["baseline1_type_only"].D_hat.between(0.5, 1.5).all()
