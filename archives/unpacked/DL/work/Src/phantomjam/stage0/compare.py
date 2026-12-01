"""Scoring (assess.score_available semantics, torch-free) and strict paired event bootstrap.

Required set = rows of the test events with scored == True and D notna (84 of 84 in v4).
A missing or non-finite required prediction makes the pooled score UNAVAILABLE; a clearly labelled
complete-case sensitivity is reported next to it, never instead of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phantomjam.evaluate import event_structure, resample_rows, score_v2, spearman

KEY = ["event_id", "pair_id"]
STRATA = ("vehicle", "setting")


class PairedKeyError(ValueError):
    """Raised when a paired comparison would need to drop or invent rows."""


def required_events(events: pd.DataFrame) -> pd.DataFrame:
    return events[events.scored.astype(bool) & events.D.notna()].copy()


# ------------------------------------------------------------------ completeness
def completeness(pred: pd.DataFrame, events: pd.DataFrame) -> dict:
    """Counts over the required set; groups: overall + each controller type."""
    req = required_events(events)
    j = req.merge(pred, on=KEY, how="left", validate="one_to_one", suffixes=("", "_p"))
    out = {}
    groups = [("overall", j)] + [(str(g), b) for g, b in j.groupby("controller_type", observed=True)]
    for name, b in groups:
        d = b["D_hat"].to_numpy(float) if "D_hat" in b else np.full(len(b), np.nan)
        missing_row = b["failed"].isna() if "failed" in b else pd.Series(True, index=b.index)
        failed = b["failed"].fillna(True).astype(bool) if "failed" in b else missing_row
        reasons = b.loc[failed & b.get("failure_reason", pd.Series("", index=b.index)).astype(str).ne(""),
                        "failure_reason"].value_counts().to_dict() if "failure_reason" in b else {}
        out[name] = {
            "n_required": int(len(b)), "n_finite": int(np.isfinite(d).sum()),
            "n_missing_row": int(missing_row.sum()), "n_failed": int(failed.sum()),
            "failure_reasons": {str(k): int(v) for k, v in reasons.items()},
            "n_nonfinite": int((~np.isfinite(d)).sum()),
            "n_non_positive_gap": int(b["non_positive_gap"].fillna(False).astype(bool).sum()) if "non_positive_gap" in b else None,
            "n_still_falling": int(b["still_falling"].fillna(False).astype(bool).sum()) if "still_falling" in b else None,
            "mean_speed_rmse": float(b["speed_rmse"].mean()) if "speed_rmse" in b else None,
            "mean_gap_rmse": float(b["gap_rmse"].mean()) if "gap_rmse" in b else None,
        }
    return out


# ------------------------------------------------------------------ scoring
def score_available(pred: pd.DataFrame, events: pd.DataFrame, n_boot: int = 1000):
    """assess.score_available semantics. Returns (summary, table|None)."""
    target = required_events(events)
    joined = target.merge(pred[KEY + ["D_hat"]], on=KEY, how="left", validate="one_to_one")
    missing = int((~np.isfinite(joined.D_hat.to_numpy(float))).sum())
    if missing:
        return {"available": False, "n_required": len(target), "n_missing_or_nonfinite": missing,
                "reason": "Required predictions failed; no complete-case score substituted"}, None
    tab = score_v2(pred, events, n_boot=n_boot)
    return {"available": True, "n_required": len(target), "n_missing_or_nonfinite": 0}, tab


def complete_case_score(pred: pd.DataFrame, events: pd.DataFrame, n_boot: int = 1000):
    """SENSITIVITY ONLY: score restricted to required rows with a finite D_hat."""
    target = required_events(events)
    j = target.merge(pred[KEY + ["D_hat"]], on=KEY, how="left", validate="one_to_one")
    ok = j[np.isfinite(j.D_hat.to_numpy(float))]
    if len(ok) < 3:
        return None
    ev2 = events.merge(ok[KEY], on=KEY, how="inner")
    return score_v2(pred, ev2, n_boot=n_boot)


def table_rows(label: str, pred: pd.DataFrame, events: pd.DataFrame, n_boot: int = 1000,
               extra: dict | None = None) -> list[dict]:
    """Rows (pooled + per controller) for the comparison table of one predictor."""
    comp = completeness(pred, events)
    summary, tab = score_available(pred, events, n_boot)
    cc = None if summary["available"] else complete_case_score(pred, events, n_boot)
    rows = []
    for grp, c in comp.items():
        r = {"model": label, "group": grp, **(extra or {}),
             "score_status": "available" if summary["available"] else "UNAVAILABLE (incomplete required set)",
             **{k: c[k] for k in ("n_required", "n_finite", "n_failed", "n_nonfinite", "n_non_positive_gap",
                                  "n_still_falling", "mean_speed_rmse", "mean_gap_rmse")},
             "failure_reasons": "; ".join(f"{k} x{v}" for k, v in c["failure_reasons"].items())}
        for src, pre in ((tab, ""), (cc, "complete_case_")):
            if src is not None and grp in src.index:
                s = src.loc[grp]
                for k in ("n_units", "n_pairs", "spearman", "spearman_lo", "spearman_hi", "mae", "mae_lo",
                          "mae_hi"):
                    r[pre + k] = float(s[k])
            else:
                for k in ("spearman", "spearman_lo", "spearman_hi", "mae", "mae_lo", "mae_hi"):
                    r[pre + k] = np.nan
        rows.append(r)
    return rows


# ------------------------------------------------------------------ strict paired bootstrap
def strict_join(events: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, a_name: str, b_name: str) -> pd.DataFrame:
    """Required rows with both predictions. Fails loudly on duplicates, key-set mismatch or non-finite."""
    req = required_events(events).reset_index(drop=True)
    for nm, p in ((a_name, a), (b_name, b)):
        if p.duplicated(KEY).any():
            raise PairedKeyError(f"{nm}: duplicate (event_id, pair_id) rows")
        miss = req.merge(p[KEY].assign(_h=1), on=KEY, how="left")["_h"].isna().sum()
        if miss:
            raise PairedKeyError(f"{nm}: {int(miss)} of {len(req)} required keys missing")
        extra = len(p.merge(req[KEY], on=KEY, how="left", indicator=True).query("_merge=='left_only'"))
        if extra:
            raise PairedKeyError(f"{nm}: {extra} keys outside the required set (key-set mismatch)")
    e = req.merge(a[KEY + ["D_hat"]].rename(columns={"D_hat": "a"}), on=KEY, how="left", validate="one_to_one")
    e = e.merge(b[KEY + ["D_hat"]].rename(columns={"D_hat": "b"}), on=KEY, how="left", validate="one_to_one")
    for col, nm in (("a", a_name), ("b", b_name)):
        bad = int((~np.isfinite(e[col].to_numpy(float))).sum())
        if bad:
            raise PairedKeyError(f"{nm}: {bad} non-finite required predictions")
    return e


def paired_bootstrap(events: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, a_name: str, b_name: str,
                     n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Paired event bootstrap of Spearman and MAE differences (a - b), overall and per controller type.

    Whole events are resampled within vehicle x setting strata (evaluate.event_structure /
    resample_rows); the same resampled rows score both predictors. Raises PairedKeyError (never
    drops rows) when the key sets differ or any prediction is non-finite.
    """
    e = strict_join(events, a, b, a_name, b_name)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    out = {"a": a_name, "b": b_name, "difference": "a - b", "n_boot": n_boot, "seed": seed, "groups": {}}
    blocks = [("overall", e)] + [(str(g), x.reset_index(drop=True))
                                 for g, x in e.groupby("controller_type", sort=True, observed=True)]
    rng = np.random.default_rng(seed)
    for name, blk in blocks:
        y, pa, pb = blk.D.to_numpy(float), blk.a.to_numpy(float), blk.b.to_numpy(float)
        rows, strata = event_structure(blk, STRATA)
        ds, dm = [], []
        for _ in range(n_boot):
            ix, _ = resample_rows(rows, strata, rng)
            ds.append(spearman(pa[ix], y[ix]) - spearman(pb[ix], y[ix]))
            dm.append(float(np.mean(np.abs(pa[ix] - y[ix])) - np.mean(np.abs(pb[ix] - y[ix]))))
        res = {"n_events": int(blk.event_id.nunique()), "n_pairs": int(len(blk)),
               "spearman_a": spearman(pa, y), "spearman_b": spearman(pb, y),
               "mae_a": float(np.mean(np.abs(pa - y))), "mae_b": float(np.mean(np.abs(pb - y)))}
        res["spearman_diff"] = res["spearman_a"] - res["spearman_b"]
        res["mae_diff"] = res["mae_a"] - res["mae_b"]
        for k, vals in (("spearman_diff", np.array(ds)), ("mae_diff", np.array(dm))):
            ok = vals[np.isfinite(vals)]
            res[f"{k}_lo"] = float(np.quantile(ok, lo_q)) if ok.size else float("nan")
            res[f"{k}_hi"] = float(np.quantile(ok, hi_q)) if ok.size else float("nan")
            res[f"{k}_n_boot_valid"] = int(ok.size)
            res[f"{k}_frac_boot_gt0"] = float((ok > 0).mean()) if ok.size else float("nan")
        out["groups"][name] = res
    return out
