"""Comparator predictions: Subhi's stored IDM / IDM-AR(1) D_hat, baselines 1 and 2 (refit), the
unconstrained cf-stability baseline (blocked unless supplied) and stored unpaired aggregates."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from phantomjam.evaluate import balanced_accuracy
from phantomjam.stage0.common import INPUTS, SUB, SUB_MODELS, WORK

KEY = ["event_id", "pair_id"]
CF_PATH = INPUTS / "cf_baseline_predictions.json"
CF_HPC_PATH = "~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json"


def _rel(p) -> str:
    try:
        return str(p.relative_to(WORK))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------ baselines 1 / 2 (port of assess.py)
def fit_simple_baselines(events: pd.DataFrame) -> dict:
    """Port of phantomjam.assess.fit_simple_baselines (assess.py imports torch via replay)."""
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
    cuts = np.r_[np.nextafter(u[0], -np.inf), (u[:-1] + u[1:]) / 2, np.nextafter(u[-1], np.inf)]
    scores = np.array([balanced_accuracy(y, -h, -c) for c in cuts])
    tied = cuts[np.isclose(scores, scores.max(), atol=1e-12, rtol=0)]
    hstar = float((tied.min() + tied.max()) / 2)
    return {"type_shares": {str(k): float(v) for k, v in shares.items()}, "pooled_share": pooled,
            "h_star": hstar, "n_labelled_train": len(train), "cut_train_balanced_accuracy": float(scores.max())}


def predict_simple_baselines(events: pd.DataFrame, fit: dict) -> dict:
    key = events[KEY].copy()
    ct = events.controller_type.astype(str)
    p1 = key.assign(D_hat=ct.map(fit["type_shares"]).fillna(fit["pooled_share"]) + 0.5)
    p2 = key.assign(D_hat=fit["h_star"] / events.h_prefall)
    return {"baseline1_type_only": p1, "baseline2_short_gap": p2}


def subhi_baselines12() -> dict:
    d = SUB / "Results" / "baselines_12"
    return {"baseline1_type_only": pd.read_csv(d / "baseline1_predictions_test.csv"),
            "baseline2_short_gap": pd.read_csv(d / "baseline2_predictions_test.csv"),
            "fit": json.loads((d / "fit_metadata.json").read_text())}


def compare_pred_frames(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    j = a[KEY + ["D_hat"]].merge(b[KEY + ["D_hat"]], on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = j[j["_merge"] == "both"]
    d = (both.D_hat_a - both.D_hat_b).abs()
    return {"n_a": int(len(a)), "n_b": int(len(b)), "n_both": int(len(both)),
            "n_only_a": int((j["_merge"] == "left_only").sum()), "n_only_b": int((j["_merge"] == "right_only").sum()),
            "max_abs_diff": float(d.max()) if len(d) else None, "mean_abs_diff": float(d.mean()) if len(d) else None,
            "n_nonfinite_a": int((~np.isfinite(both.D_hat_a)).sum()), "n_nonfinite_b": int((~np.isfinite(both.D_hat_b)).sum())}


# ------------------------------------------------------------------ Subhi's stored IDM predictions
def load_subhi_dhat(which: str, test_events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Subhi baseline3/4 per-pair D_hat. His CSV is keyed by (event_id, position); pair_id comes from the
    event table via (event_id, position). Key sets and recorded-D consistency are validated."""
    path = {"baseline3": SUB_MODELS / "baseline3_idm" / "baseline3_dhat_amendment3_test.csv",
            "baseline4": SUB_MODELS / "baseline4_idm_ar1" / "baseline4_dhat_amendment3_test.csv"}[which]
    raw = pd.read_csv(path)
    ev = test_events[["event_id", "pair_id", "position", "D", "lead_depth", "foll_start"]]
    if ev.duplicated(["event_id", "position"]).any():
        raise ValueError("event table has duplicate (event_id, position)")
    if raw.duplicated(["event_id", "position"]).any():
        raise ValueError(f"{path.name}: duplicate (event_id, position)")
    j = raw.merge(ev, on=["event_id", "position"], how="outer", indicator=True, suffixes=("", "_ev"))
    chk = {"file": str(path.relative_to(SUB)), "n_rows_file": int(len(raw)),
           "n_only_in_file": int((j["_merge"] == "left_only").sum()),
           "n_only_in_events": int((j["_merge"] == "right_only").sum()),
           "replay_status_counts": raw["replay_status"].value_counts().to_dict(),
           "source": "Subhi's own simulator (src_main idm_replay.py / idm_ar1_replay.py), NOT the canonical replay"}
    if chk["n_only_in_file"] or chk["n_only_in_events"]:
        raise ValueError(f"{path.name}: key sets differ from the 84 test pairs: {chk}")
    b = j[j["_merge"] == "both"]
    chk["max_abs_recorded_D_diff"] = float((b.recorded_D - b.D).abs().max())
    chk["max_abs_lead_depth_diff"] = float((b.lead_depth - b.lead_depth_ev).abs().max())
    chk["max_abs_foll_start_diff"] = float((b.foll_start - b.foll_start_ev).abs().max())
    out = b[["event_id", "pair_id", "Dhat"]].rename(columns={"Dhat": "D_hat"}).reset_index(drop=True)
    out["pair_id"] = out["pair_id"].astype(test_events["pair_id"].dtype)
    out["failed"] = ~b["replay_status"].eq("ok").to_numpy()
    out["failure_reason"] = np.where(out["failed"], b["replay_status"].to_numpy(), "")
    out["non_positive_gap"] = (b["nonpositive_gap_count"] if which == "baseline3"
                               else b["nonpositive_gap_count_total"]).to_numpy() > 0
    out["still_falling"] = (b["still_falling_at_boundary"] if which == "baseline3"
                           else b["still_falling_seed_count"] > 0).to_numpy().astype(bool)
    if which == "baseline4":
        seeds = [c for c in raw.columns if re.fullmatch(r"Dhat_seed_\d+", c)]
        chk["n_noise_seeds"] = len(seeds)
        chk["note_mean"] = "Dhat = mean of D over noise seeds (Subhi's own RNG streams, not Siddharth's)"
    return out, chk


# ------------------------------------------------------------------ unconstrained cf baseline
def load_cf_baseline(test_events: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    """Per-pair predictions of Siddharth's verified unconstrained cf-stability MLP, if supplied."""
    if not CF_PATH.exists():
        return None, {"status": "BLOCKED",
                      "reason": "per-pair predictions are not in the archives (Results/runs is git-ignored; HPC only)",
                      "needed_file": _rel(CF_PATH),
                      "copy_from_hpc": CF_HPC_PATH,
                      "expected_format": "JSON list of records with event_id, pair_id, D_hat (as written by "
                                         "pandas.DataFrame.to_json(orient='records'))"}
    df = pd.read_json(CF_PATH, orient="records", dtype=False)
    need = {"event_id", "pair_id", "D_hat"}
    if need - set(df.columns):
        raise ValueError(f"{CF_PATH.name} lacks columns {sorted(need - set(df.columns))}")
    df["pair_id"] = df["pair_id"].astype(test_events["pair_id"].dtype)
    return df, {"status": "LOADED", "n_rows": int(len(df)), "path": _rel(CF_PATH)}


# ------------------------------------------------------------------ stored (not rerun) aggregates
def stored_references() -> dict:
    """Unpaired aggregate rows from Siddharth's stored results. NOT rerun, NOT paired."""
    p1 = json.loads((WORK / "Results" / "learned" / "pass1.json").read_text())
    rows, cf_type = [], {}
    for r in p1:
        rows.append({"model": f"siddharth_primary_monotone_seed{r['seed']} (stored, not rerun)", "group": "overall",
                     "spearman": r["spearman"], "spearman_lo": r["spearman_lo"], "spearman_hi": r["spearman_hi"],
                     "mae": r["mae"], "mae_lo": r["mae_lo"], "mae_hi": r["mae_hi"],
                     "n_units": r["n_units"], "n_pairs": r["n_pairs"]})
        for g, w in r["pass1"]["within_type"].items():
            rows.append({"model": f"siddharth_primary_monotone_seed{r['seed']} (stored, not rerun)", "group": g,
                         "spearman": w["spearman"], "spearman_lo": w["spearman_lo"], "spearman_hi": w["spearman_hi"],
                         "mae": w["mae"], "mae_lo": w["mae_lo"], "mae_hi": w["mae_hi"],
                         "n_units": int(w["n_units"]), "n_pairs": int(w["n_pairs"])})
            for bname, v in w["baselines"].items():
                cf_type.setdefault(bname, {}).setdefault(g, set()).add(v if isinstance(v, str) else round(float(v), 12))
    state = (WORK / "STATE.md").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"overall Spearman ([0-9]+\.[0-9]+), MAE ([0-9]+\.[0-9]+)", state)
    cf_pooled = {"spearman": float(m.group(1)), "mae": float(m.group(2)), "source": "STATE.md line "
                 "'Baseline 5: ... overall Spearman 0.879, MAE 0.048' (rounded to 3 d.p.)"} if m else None
    per_type = {b: {g: sorted(s, key=str) for g, s in d.items()} for b, d in cf_type.items()}
    for r in (cf_pooled,):
        if r:
            rows.append({"model": "cf_stability_mlp_unconstrained (stored, not rerun)", "group": "overall",
                         "spearman": r["spearman"], "mae": r["mae"]})
    for g, vals in per_type.get("baseline5_cf_stability_mlp", {}).items():
        rows.append({"model": "cf_stability_mlp_unconstrained (stored, not rerun)", "group": g,
                     "spearman": vals[0] if len(vals) == 1 else np.nan, "mae": np.nan})
    return {"rows": rows, "cf_pooled": cf_pooled, "stored_baseline_per_type_spearman": per_type}
