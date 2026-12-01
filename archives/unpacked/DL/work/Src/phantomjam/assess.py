"""Registered simple baselines and honest pooled v4 scoring of available predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from phantomjam.evaluate import balanced_accuracy, score_v2, pass1_v2, event_structure, resample_rows, spearman
from phantomjam.replay import replay_events


def fit_simple_baselines(events):
    train = events[(events.split == "train") & events.scored.astype(bool) & events.label.notna()]
    if len(train) == 0:
        raise ValueError("No labelled training events")
    pooled = float(train.label.mean())
    shares = train.groupby("controller_type", observed=True).label.mean().to_dict()
    h = train.h_prefall.to_numpy(float)
    y = train.label.to_numpy(bool)
    ok = np.isfinite(h) & (h > 0)
    h, y = h[ok], y[ok]
    if not len(h) or len(np.unique(y)) != 2:
        raise ValueError("short-gap cut requires both labelled training classes")
    u = np.unique(h)
    cuts = np.r_[np.nextafter(u[0], -np.inf), (u[:-1]+u[1:])/2, np.nextafter(u[-1], np.inf)]
    scores = np.array([balanced_accuracy(y, -h, -c) for c in cuts])
    tied = cuts[np.isclose(scores, scores.max(), atol=1e-12, rtol=0)]
    hstar = float((tied.min()+tied.max())/2)
    return {"type_shares": {str(k): float(v) for k, v in shares.items()},
            "pooled_share": pooled, "h_star": hstar,
            "n_labelled_train": len(train), "cut_train_balanced_accuracy": float(scores.max())}


def predict_simple_baselines(events, fit):
    key = events[["event_id", "pair_id"]].copy()
    p1 = key.assign(D_hat=events.controller_type.map(fit["type_shares"]).fillna(fit["pooled_share"])+0.5)
    p2 = key.assign(D_hat=fit["h_star"] / events.h_prefall)
    return {"baseline1_type_only": p1, "baseline2_short_gap": p2}


def score_available(pred, events, n_boot=1000):
    """Never silently drop simulation failures. A missing required prediction makes score unavailable."""
    target = events[events.scored.astype(bool) & events.D.notna()]
    joined = target.merge(pred[["event_id", "pair_id", "D_hat"]], on=["event_id", "pair_id"],
                          how="left", validate="one_to_one")
    missing = int((~np.isfinite(joined.D_hat)).sum())
    if missing:
        return {"available": False, "n_required": len(target), "n_missing_or_nonfinite": missing,
                "reason": "Required predictions failed; no complete-case score substituted"}, None
    tab = score_v2(pred, events, n_boot=n_boot)
    return {"available": True, "scores": tab.reset_index(names="group").to_dict(orient="records")}, tab


def bootstrap_difference(model, baseline, events, n_boot=1000, seed=0):
    """Paired Spearman differences: entire events resampled in the registered strata."""
    e = events[events.scored.astype(bool) & events.D.notna()].copy()
    e = e.merge(model[["event_id", "pair_id", "D_hat"]].rename(columns={"D_hat":"model"}), on=["event_id","pair_id"])
    e = e.merge(baseline[["event_id", "pair_id", "D_hat"]].rename(columns={"D_hat":"baseline"}), on=["event_id","pair_id"]).reset_index(drop=True)
    if not np.isfinite(e[["model", "baseline"]]).all().all():
        return {"available": False}
    rows, strata = event_structure(e, ("vehicle", "setting"))
    rng = np.random.default_rng(seed)
    m, b, y = e.model.to_numpy(), e.baseline.to_numpy(), e.D.to_numpy()
    ds = []
    for _ in range(n_boot):
        ix, _ = resample_rows(rows, strata, rng)
        ds.append(spearman(m[ix], y[ix])-spearman(b[ix], y[ix]))
    ds = np.array(ds)
    ds = ds[np.isfinite(ds)]
    return {"difference": spearman(m, y)-spearman(b, y),
            "lo": float(np.quantile(ds, .025)) if len(ds) else None,
            "hi": float(np.quantile(ds, .975)) if len(ds) else None,
            "n_boot_valid": len(ds)}


def assess(model, data, out_dir, n_boot=1000, extra_predictions=None):
    """Save real replay, trajectories, available baseline scores, and explicitly incomplete verdict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events, pairs = data["events"], data["pairs"]
    test = events[events.split == "test"].copy()
    pred, trajectories = replay_events(model, pairs, test, return_trajectories=True)
    pred.to_json(out/"predictions.json", orient="records", indent=2)
    (out/"trajectories.json").write_text(json.dumps(trajectories), encoding="utf-8")
    fit = fit_simple_baselines(events)
    baselines = predict_simple_baselines(test, fit)
    baselines.update(extra_predictions or {})
    summary, model_score = score_available(pred, test, n_boot)
    scores, details, diffs = {}, {}, {}
    for name, bp in baselines.items():
        bp.to_json(out/f"{name}_predictions.json", orient="records", indent=2)
        details[name], tab = score_available(bp, test, n_boot)
        if tab is not None:
            scores[name] = tab
        diffs[name] = bootstrap_difference(pred, bp, test, n_boot)
    required = {"baseline1_type_only", "baseline2_short_gap", "baseline3_idm",
                "baseline4_idm_ar1", "baseline5_cf_stability_mlp"}
    missing = sorted(required-set(scores))
    verdict = {"passed": None, "reason": "Registered baseline results missing", "missing": missing}
    if model_score is not None and not missing:
        verdict = pass1_v2(model_score, scores)
    result = {"analysis": "amended analysis (3)", "model": summary,
              "baselines": details, "baseline_fit": fit, "baseline_differences": diffs,
              "pass1": verdict, "n_failed": int(pred.failed.sum()),
              "n_non_positive_gap": int(pred.non_positive_gap.sum()),
              "n_still_falling": int(pred.still_falling.sum()),
              "mean_speed_rmse": float(pred.speed_rmse.mean()), "mean_gap_rmse": float(pred.gap_rmse.mean())}
    # pandas encodes scientific NaNs as null; retain every prediction row on disk.
    (out/"evaluation.json").write_text(pd.Series(result).to_json(indent=2), encoding="utf-8")
    return result
