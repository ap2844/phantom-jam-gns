"""EXPLORATORY R4 and R5. Definitions proposed 1 Dec 2026, NOT agreed by the team.

The definitions, word for word as proposed, are in DEFINITIONS and are written at the top of
Results/exploratory/README.md by the Colab job. The operational readings below are fixed here, before
any result.

- "Labelled v4 AstaZero pairs (all splits)": rows of Data/processed/astazero/events_v4.parquet that are
  scored and have a measured D (dead band included), every split (train, val, test). This is the pair
  set Pass 1 scores under A3. The stricter reading (only pairs with a grows / dies label at 1.05) is
  reported alongside as a sensitivity.
- Event bootstrap: 1000 resamples (Configs/eval.toml n_boot, seed 0); in each, every type's events are
  drawn with replacement within that type's vehicle x setting strata (phantomjam.evaluate's
  event_structure / resample_rows), all pairs of an event moving together. Medians and differences of
  medians come from the same draws. 95% percentile intervals.
- Margin ordering: phantomjam.margin's readout (speed bins of Configs/stats.toml with at least 600 rows
  per type, v_e = the type's mean speed in the bin, equilibrium gap by Brent in the type's 5th to 95th
  percentile gap band). A case is one (speed bin, seed) where BOTH ACC-min and ACC-max have an
  equilibrium in their band; the share is the fraction of cases with m(ACC-min) < m(ACC-max).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import event_structure, resample_rows
from .margin import margin_curve, speed_bins_for_type, torch_accel, torch_derivatives

TYPES = ("human", "ACC-min", "ACC-max")

DEFINITIONS = {
    "R5": ("R5 human vs ACC: median measured D per type over all labelled v4 AstaZero pairs (all "
           "splits), event-bootstrap 95% intervals, and the difference human minus each ACC type. No "
           "model-side R5 (the human margin is not identified; decided 1 Dec)."),
    "R4": ("R4 headway ordering: median measured D for ACC-min vs ACC-max with the interval of the "
           "difference; plus margin ordering in the speed bins where both types have an equilibrium "
           "(main model early, every seed, from margin.py): share of bin x seed cases with "
           "m(ACC-min) < m(ACC-max). Also the same margin readout for registered B5, labelled as a "
           "readout only."),
    "closed_loop": ("Closed-loop error (EXPLORATORY; definition proposed 1 Dec 2026, not agreed by the "
                    "team). Non-overlapping 60 s windows from each test chunk of by_run_time_blocks, pair "
                    "mode, recorded leader, initial gap and speed recorded. Models: B3; B4 (noise on, seeds "
                    "0 to 19, its existing AR(1) start rule, mean of the per-seed metrics); registered B5; "
                    "main model early (noise off; each seed and the mean of per-seed metrics). Metrics per "
                    "type and pooled: gap RMSE, speed RMSE, share of windows with a collision (gap <= 0), "
                    "share completed. Intervals by resampling chunks within type, seed 0, 1000 resamples."),
}

DIFFS = (("human", "ACC-min"), ("human", "ACC-max"), ("ACC-min", "ACC-max"))


def labelled_pairs(ev: pd.DataFrame, reading: str = "scored_with_D") -> pd.DataFrame:
    d = ev[ev["scored"].astype(bool) & ev["D"].notna()]
    if reading == "labelled_1.05":
        d = d[d["label"].notna()]
    elif reading != "scored_with_D":
        raise ValueError(reading)
    return d.reset_index(drop=True)


def median_bootstrap(pairs: pd.DataFrame, n_boot: int = 1000, seed: int = 0, ci: float = 0.95,
                     strata=("vehicle", "setting"), types=TYPES) -> pd.DataFrame:
    """Median D per type and the differences in DIFFS, with event-bootstrap percentile intervals."""
    blocks = {}
    for t in types:
        b = pairs[pairs["controller_type"].astype(str) == t].reset_index(drop=True)
        if len(b):
            rows, labels = event_structure(b, strata)
            blocks[t] = (b["D"].to_numpy(float), rows, labels, b)
    rng = np.random.default_rng(seed)
    boot = {t: np.empty(n_boot) for t in blocks}
    for i in range(n_boot):
        for t, (d, rows, labels, _) in blocks.items():
            idx, _ = resample_rows(rows, labels, rng)
            boot[t][i] = np.median(d[idx])
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    out = []
    for t, (d, _, _, b) in blocks.items():
        out.append({"quantity": f"median D, {t}", "estimate": float(np.median(d)),
                    "lo": float(np.quantile(boot[t], lo_q)), "hi": float(np.quantile(boot[t], hi_q)),
                    "n_pairs": int(len(b)), "n_events": int(b["event_id"].nunique())})
    for a, c in DIFFS:
        if a in blocks and c in blocks:
            diff = boot[a] - boot[c]
            out.append({"quantity": f"median D difference, {a} minus {c}",
                        "estimate": float(np.median(blocks[a][0]) - np.median(blocks[c][0])),
                        "lo": float(np.quantile(diff, lo_q)), "hi": float(np.quantile(diff, hi_q)),
                        "n_pairs": int(len(blocks[a][3]) + len(blocks[c][3])),
                        "n_events": int(blocks[a][3]["event_id"].nunique()
                                        + blocks[c][3]["event_id"].nunique())})
    return pd.DataFrame(out)


def margin_curves(models: dict, pairs: pd.DataFrame, stats: dict, width: float, min_rows: int,
                  types=TYPES) -> pd.DataFrame:
    """models[(ctype, seed)] -> float64 torch model. One row per (type, seed, speed bin)."""
    rows = []
    bins = {t: speed_bins_for_type(t, pairs, stats, width, min_rows) for t in types}
    for (ctype, seed), model in sorted(models.items(), key=lambda kv: (types.index(kv[0][0]), kv[0][1])):
        for rec in margin_curve(torch_accel(model),
                                lambda s, dv, v, m=model: torch_derivatives(m, s, dv, v), bins[ctype]):
            rows.append({"type": ctype, "seed": seed, **rec})
    return pd.DataFrame(rows)


def margin_ordering(curves: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Cases (speed bin, seed) where both ACC types have an equilibrium; share with m(min) < m(max)."""
    def eq(df):
        d = df[pd.to_numeric(df["s_e"], errors="coerce").notna()]
        return d.set_index(["speed_bin", "seed"])["m"].astype(float)
    a, b = eq(curves[curves["type"] == "ACC-min"]), eq(curves[curves["type"] == "ACC-max"])
    both = a.index.intersection(b.index)
    cases = pd.DataFrame({"m_ACC_min": a.loc[both], "m_ACC_max": b.loc[both]}).reset_index()
    cases["m_min_below_m_max"] = cases["m_ACC_min"] < cases["m_ACC_max"]
    n = int(len(cases))
    summary = {"cases": n, "min_below_max": int(cases["m_min_below_m_max"].sum()),
               "share": float(cases["m_min_below_m_max"].mean()) if n else float("nan"),
               "speed_bins": sorted(cases["speed_bin"].unique().tolist(),
                                    key=lambda s: float(s.split("-")[0])),
               "seeds": sorted(int(s) for s in cases["seed"].unique())}
    return cases, summary
