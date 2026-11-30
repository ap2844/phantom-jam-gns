"""Recompute Pass 1 (amended analysis (3)) for baselines 1 to 5 on the v4 pooled AstaZero test set.

Reads the committed D_hat files, joins them to events_v4.parquet on (event_id, pair_id) and calls
phantomjam.evaluate.score_v2 with the registered settings of Configs/eval.toml (events resampled
within vehicle x setting strata, n_boot and seed from the config). Nothing is fitted or replayed here.
Row "B5" is the monotone drift ensemble, NOT the registered Baseline 5.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from phantomjam.evaluate import score_v2

ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "Data" / "processed" / "astazero" / "events_v4.parquet"
M = ROOT / "Results" / "models"
OUT = ROOT / "Results" / "baselines_scores"

SOURCES = {
    "B1 type only": (ROOT / "Results/baselines_12/baseline1_predictions_test.csv", "D_hat"),
    "B2 short gap": (ROOT / "Results/baselines_12/baseline2_predictions_test.csv", "D_hat"),
    "B3 IDM": (M / "baseline3_idm/baseline3_dhat_amendment3_test.csv", "Dhat"),
    "B4 IDM + AR(1) (mean of 20 seeds)": (M / "baseline4_idm_ar1/baseline4_dhat_amendment3_test.csv", "Dhat"),
    "B5 monotone drift ensemble (not registered B5)":
        (M / "baseline5_cf_stability_mlp/baseline5_dhat_amendment3_test.csv", "D_hat_ensemble"),
}


def load_pred(path: Path, col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "pair_id" not in df.columns:
        df["pair_id"] = df["position"]
    return df[["event_id", "pair_id", col]].rename(columns={col: "D_hat"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL|CSV|COLUMN",
                    help="also score this D_hat file (repeatable)")
    ap.add_argument("--only-extra", action="store_true", help="score only the --extra files")
    ap.add_argument("--out", default="pass1_v4_recomputed.csv", help="file name inside Results/baselines_scores")
    args = ap.parse_args()
    sources = {} if args.only_extra else dict(SOURCES)
    for item in args.extra:
        label, path, col = item.split("|")
        sources[label] = (ROOT / path, col)
    cfg = tomllib.loads((ROOT / "Configs" / "eval.toml").read_text())
    ev = pd.read_parquet(EVENTS)
    test = ev[(ev["split"] == "test") & ev["scored"].astype(bool) & ev["D"].notna()].copy()
    rows = []
    for name, (path, col) in sources.items():
        pred = load_pred(path, col)
        s = score_v2(pred, test, n_boot=int(cfg["n_boot"]), seed=int(cfg.get("seed", 0)))
        o = s.loc["overall"] if "overall" in s.index else s.iloc[0]
        rows.append({"predictor": name, "n_pairs": int(o["n_pairs"]), "n_events": int(o["n_units"]),
                     "spearman": o["spearman"], "lo": o["spearman_lo"], "hi": o["spearman_hi"],
                     "mae": o["mae"], "mae_lo": o["mae_lo"], "mae_hi": o["mae_hi"]})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / args.out, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
