"""EXPLORATORY, not part of Pass 1: Spearman of D_hat against D within each controller type.

v4 pooled AstaZero test set (scored pairs with a D). Point estimates only; per-type event counts are
small (see n_events), so no interval is given. B1 is constant within a type and is skipped.
Output: Results/baselines_scores/within_type_exploratory.csv
"""
import pandas as pd
from scipy.stats import spearmanr

from .score_baselines import EVENTS, OUT, SOURCES, load_pred

USE = ["B2 short gap", "B3 IDM", "B4 IDM + AR(1) (mean of 20 seeds)",
       "B5 monotone drift ensemble (not registered B5)"]


def main() -> None:
    ev = pd.read_parquet(EVENTS)
    test = ev[(ev["split"] == "test") & ev["scored"].astype(bool) & ev["D"].notna()]
    rows = []
    for name in USE:
        path, col = SOURCES[name]
        df = test.merge(load_pred(path, col), on=["event_id", "pair_id"], validate="one_to_one")
        for ctype, g in [("all (pooled)", df)] + list(df.groupby("controller_type", observed=True)):
            rho = spearmanr(g["D_hat"], g["D"]).statistic
            rows.append({"predictor": name.replace(" (not registered B5)", ""), "controller_type": ctype,
                         "n_pairs": len(g), "n_events": g["event_id"].nunique(),
                         "spearman": rho, "note": "EXPLORATORY, not Pass 1"})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "within_type_exploratory.csv", index=False)
    print(res.drop(columns="note").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
