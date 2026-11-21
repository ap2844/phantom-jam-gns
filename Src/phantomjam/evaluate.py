"""Event-level evaluation of predicted depth ratios.

score() compares predicted depth ratios D_hat with grows / dies labels per (event, pair). Intervals
come from resampling whole events (all pairs of an event move together), within strata formed by
the event's vehicle and setting. Nothing here computes events or labels from data.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

KEY = ("event_id", "pair_id")


# ---------------------------------------------------------------- metrics
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count half). NaN if one class is missing."""
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced_accuracy(y: np.ndarray, s: np.ndarray, threshold: float) -> float:
    """Mean of sensitivity and specificity for the rule 'grows if s > threshold'."""
    y = np.asarray(y, dtype=bool)
    if y.all() or (~y).all():
        return float("nan")
    pred = np.asarray(s) > threshold
    return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))


# ---------------------------------------------------------------- grouped bootstrap
def event_structure(df: pd.DataFrame, strata: Sequence[str]) -> tuple[list[np.ndarray], np.ndarray]:
    """Row positions of each event, and a stratum label per event.

    An event's stratum is the combination of the distinct values its pairs take in each strata
    column (e.g. "Tesla(Model3)|ACC-min"), so events spanning several vehicles form their own stratum.
    """
    groups = df.groupby("event_id", sort=True, observed=True).indices
    rows, labels = [], []
    for eid, idx in groups.items():
        rows.append(np.asarray(idx))
        part = df.iloc[idx]
        labels.append("|".join(",".join(sorted(map(str, part[c].unique()))) for c in strata))
    return rows, np.asarray(labels, dtype=object)


def resample_rows(event_rows: list[np.ndarray], event_strata: np.ndarray,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One bootstrap draw: within each stratum, draw as many events as it holds, with replacement.
    Returns (row positions, chosen event positions)."""
    chosen = []
    for s in np.unique(event_strata):
        members = np.flatnonzero(event_strata == s)
        chosen.append(rng.choice(members, size=members.size, replace=True))
    chosen = np.concatenate(chosen)
    return np.concatenate([event_rows[e] for e in chosen]), chosen


def _score_block(df: pd.DataFrame, pred_col: str, label_col: str, threshold: float, n_boot: int,
                 ci: float, strata: Sequence[str], rng: np.random.Generator) -> dict:
    y = df[label_col].to_numpy().astype(bool)
    s = df[pred_col].to_numpy(dtype=float)
    out = {"n_events": int(df["event_id"].nunique()), "n_pairs": int(len(df)),
           "n_grow": int(y.sum()), "n_die": int((~y).sum()),
           "auroc": auroc(y, s), "bacc": balanced_accuracy(y, s, threshold)}
    rows, labels = event_structure(df, strata)
    au, ba = [], []
    for _ in range(n_boot):
        idx, _ = resample_rows(rows, labels, rng)
        au.append(auroc(y[idx], s[idx]))
        ba.append(balanced_accuracy(y[idx], s[idx], threshold))
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    for name, vals in (("auroc", np.array(au)), ("bacc", np.array(ba))):
        ok = vals[~np.isnan(vals)]
        out[f"{name}_lo"] = float(np.quantile(ok, lo)) if ok.size else float("nan")
        out[f"{name}_hi"] = float(np.quantile(ok, hi)) if ok.size else float("nan")
        out[f"{name}_n_boot_valid"] = int(ok.size)
    return out


def score(predictions: pd.DataFrame, events: pd.DataFrame, threshold: float = 1.0,
          n_boot: int = 1000, ci: float = 0.95, seed: int = 0,
          strata: Sequence[str] = ("vehicle", "setting"), group_col: str = "controller_type",
          pred_col: str = "D_hat", label_col: str = "label") -> pd.DataFrame:
    """AUROC and balanced accuracy of D_hat against grows / dies labels, overall and per type.

    predictions: one row per (event_id, pair_id) with column `pred_col` (predicted depth ratio).
    events:      one row per (event_id, pair_id) with `label_col` (1 = grows, 0 = dies,
                 NaN = dead band / excluded), `group_col` and the `strata` columns.
    threshold:   balanced accuracy predicts "grows" when D_hat > threshold.
    Returns one row per group ("overall" and each controller type present), with point estimates,
    percentile intervals from `n_boot` resamples of whole events, and counts.
    """
    need_p = set(KEY) | {pred_col}
    need_e = set(KEY) | {label_col, group_col, *strata}
    if missing := need_p - set(predictions.columns):
        raise KeyError(f"predictions missing columns {sorted(missing)}")
    if missing := need_e - set(events.columns):
        raise KeyError(f"events missing columns {sorted(missing)}")
    if predictions.duplicated(list(KEY)).any() or events.duplicated(list(KEY)).any():
        raise ValueError("duplicate (event_id, pair_id) rows")
    df = events.merge(predictions[list(KEY) + [pred_col]], on=list(KEY), how="left",
                      validate="one_to_one")
    if df[pred_col].isna().any():
        raise ValueError(f"{int(df[pred_col].isna().sum())} labelled pairs have no prediction")
    if df.groupby("event_id", observed=True)[group_col].nunique().max() > 1:
        raise ValueError("an event mixes controller types")
    excluded = df[label_col].isna()
    lab = df.loc[~excluded, label_col]
    if not lab.isin([0, 1]).all():
        raise ValueError("labels must be 0, 1 or NaN")
    rng = np.random.default_rng(seed)
    kept = df[~excluded].reset_index(drop=True)
    blocks = [("overall", kept)] + [(str(g), b.reset_index(drop=True)) for g, b in
                                    kept.groupby(group_col, sort=True, observed=True)]
    res = []
    for name, block in blocks:
        r = _score_block(block, pred_col, label_col, threshold, n_boot, ci, strata, rng)
        ex = excluded if name == "overall" else excluded & (df[group_col].astype(str) == name)
        r["n_excluded"] = int(ex.sum())
        res.append(pd.Series(r, name=name))
    return pd.DataFrame(res)
