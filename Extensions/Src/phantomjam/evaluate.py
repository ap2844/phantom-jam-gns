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


# ---------------------------------------------------------------- amended analysis (A3)
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties). NaN if fewer than 3 values or either
    input is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def meets_small_type_rule(df: pd.DataFrame, label_col: str, unit_col: str, min_pairs: int = 10,
                          min_units: int = 5) -> bool:
    """Prereg 8 on a set of labelled pairs: >= min_pairs of each class from >= min_units units."""
    lab = df[df[label_col].notna()]
    g, d = lab[lab[label_col] == 1], lab[lab[label_col] == 0]
    return bool(len(g) >= min_pairs and len(d) >= min_pairs
                and g[unit_col].nunique() >= min_units and d[unit_col].nunique() >= min_units)


def score_v2(predictions: pd.DataFrame, events: pd.DataFrame, n_boot: int = 1000,
             ci: float = 0.95, seed: int = 0, strata: Sequence[str] = ("vehicle", "setting"),
             group_col: str = "controller_type", pred_col: str = "D_hat", target_col: str = "D",
             label_col: str = "label", unit_col: str = "event_id", threshold: float = 1.0,
             min_pairs: int = 10, min_units: int = 5) -> pd.DataFrame:
    """Amended Pass 1 (Docs/prereg_amendment_1.md, A3).

    Pairs: rows of `events` that are scored and have a measured D (dead band included).
    Per group ("overall" and each controller type): Spearman rank correlation of D_hat with D and
    the mean absolute error |D_hat - D|, each with a percentile interval from `n_boot` resamples of
    whole units (events, or scoring units for mixed-type events) within the strata. AUROC and
    balanced accuracy (via score()) are filled in only where the group's labelled pairs meet the
    small-type rule; otherwise they are NaN and `auroc_reported` is False.
    """
    need_e = set(KEY) | {target_col, label_col, group_col, unit_col, "scored", *strata}
    if missing := need_e - set(events.columns):
        raise KeyError(f"events missing columns {sorted(missing)}")
    if missing := (set(KEY) | {pred_col}) - set(predictions.columns):
        raise KeyError(f"predictions missing columns {sorted(missing)}")
    if predictions.duplicated(list(KEY)).any() or events.duplicated(list(KEY)).any():
        raise ValueError("duplicate (event_id, pair_id) rows")
    ev = events[events["scored"].astype(bool) & events[target_col].notna()]
    df = ev.merge(predictions[list(KEY) + [pred_col]], on=list(KEY), how="left",
                  validate="one_to_one")
    if df[pred_col].isna().any():
        raise ValueError(f"{int(df[pred_col].isna().sum())} scored pairs have no prediction")
    if df.groupby(unit_col, observed=True)[group_col].nunique().max() > 1:
        raise ValueError("a scoring unit mixes controller types; use the unit column")
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    blocks = [("overall", df)] + [(str(g), b.reset_index(drop=True)) for g, b in
                                  df.groupby(group_col, sort=True, observed=True)]
    res = []
    for name, b in blocks:
        s, y = b[pred_col].to_numpy(float), b[target_col].to_numpy(float)
        r = {"n_units": int(b[unit_col].nunique()), "n_pairs": int(len(b)),
             "spearman": spearman(s, y), "mae": float(np.mean(np.abs(s - y)))}
        rows, labels = event_structure(b.drop(columns="event_id").rename(
            columns={unit_col: "event_id"}) if unit_col != "event_id" else b, strata)
        sp, ma = [], []
        for _ in range(n_boot):
            idx, _ = resample_rows(rows, labels, rng)
            sp.append(spearman(s[idx], y[idx]))
            ma.append(float(np.mean(np.abs(s[idx] - y[idx]))))
        for k, vals in (("spearman", np.array(sp)), ("mae", np.array(ma))):
            ok = vals[~np.isnan(vals)]
            r[f"{k}_lo"] = float(np.quantile(ok, lo_q)) if ok.size else float("nan")
            r[f"{k}_hi"] = float(np.quantile(ok, hi_q)) if ok.size else float("nan")
            r[f"{k}_n_boot_valid"] = int(ok.size)
        r["auroc_reported"] = meets_small_type_rule(b, label_col, unit_col, min_pairs, min_units)
        r.update({k: float("nan") for k in ("auroc", "auroc_lo", "auroc_hi", "bacc", "bacc_lo",
                                            "bacc_hi")})
        if r["auroc_reported"]:
            lab = b[b[label_col].notna()]
            e2 = lab.drop(columns=[pred_col])
            p2 = lab[list(KEY) + [pred_col]]
            if unit_col != "event_id":
                e2 = e2.assign(event_id=e2[unit_col])
                p2 = p2.assign(event_id=lab[unit_col].to_numpy())
            sc = score(p2, e2, threshold=threshold, n_boot=n_boot, ci=ci, seed=seed,
                       strata=strata, group_col=group_col, pred_col=pred_col,
                       label_col=label_col).loc["overall"]
            for k in ("auroc", "auroc_lo", "auroc_hi", "bacc", "bacc_lo", "bacc_hi"):
                r[k] = float(sc[k])
        res.append(pd.Series(r, name=name))
    return pd.DataFrame(res)


def pass1_v2(model: pd.Series | pd.DataFrame,
             baselines: dict[str, pd.Series | pd.DataFrame]) -> dict:
    """Pass 1 v2: A3 rule, judged on the pooled test set only (amendment 2, A7).

    model, baselines: score_v2() results. A DataFrame is judged on its "overall" row; a Series is
    taken to be that row. Passed if the model's Spearman lower bound is above 0 and its point
    estimate is above every baseline's pooled point estimate.

    Within-type rows (DataFrame input) are reported under "within_type" with counts and intervals
    and are never judged (A7). A baseline whose within-type Spearman is undefined (baseline 1 is
    constant within a type) is reported as "undefined". If a baseline's *pooled* Spearman is
    undefined, the verdict is None (undecided) with the reason.
    """
    def pooled(x):
        return x.loc["overall"] if isinstance(x, pd.DataFrame) else x

    m, bs = pooled(model), {k: pooled(b) for k, b in baselines.items()}
    undefined = sorted(k for k, b in bs.items() if not np.isfinite(b["spearman"]))
    lower_ok = bool(np.isfinite(m["spearman_lo"]) and m["spearman_lo"] > 0)
    beats = {k: bool(m["spearman"] > b["spearman"]) for k, b in bs.items()
             if np.isfinite(b["spearman"])}
    out = {"judged_on": "overall", "lower_bound_above_0": lower_ok, "beats": beats}
    if undefined:
        out.update(passed=None, reason=f"baseline pooled Spearman undefined: {undefined}")
    else:
        out.update(passed=bool(lower_ok and all(beats.values())), reason=None)
    if isinstance(model, pd.DataFrame):
        keep = [c for c in ("n_units", "n_pairs", "spearman", "spearman_lo", "spearman_hi", "mae",
                            "mae_lo", "mae_hi", "auroc_reported", "auroc", "auroc_lo", "auroc_hi")
                if c in model.columns]
        wt = {}
        for g in (x for x in model.index if x != "overall"):
            r = {"judged": False, **{c: model.loc[g, c] for c in keep}, "baselines": {}}
            for k, b in baselines.items():
                if isinstance(b, pd.DataFrame) and g in b.index:
                    v = b.loc[g, "spearman"]
                    r["baselines"][k] = float(v) if np.isfinite(v) else "undefined"
            wt[str(g)] = r
        out["within_type"] = wt
    return out
