
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from phantomjam.evaluate import score_v2


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data" / "processed" / "astazero" / "events_v4.parquet"
OUT = ROOT / "Results" / "baselines_12"

LABEL_COL = "label"
KEY = ["event_id", "pair_id"]


def labelled(df):
    return df[
        df["scored"].astype(bool)
        & df["D"].notna()
        & df[LABEL_COL].isin([0.0, 1.0])
    ].copy()


def fit_baseline1(train):
    """Controller-type-only baseline: D_hat = 0.5 + p."""

    train_lab = labelled(train)

    if train_lab.empty:
        raise ValueError("No labelled training pairs for Baseline 1.")

    pooled_p = float(train_lab[LABEL_COL].mean())

    type_rates = (
        train_lab.groupby("controller_type")[LABEL_COL]
        .mean()
        .to_dict()
    )

    return type_rates, pooled_p


def predict_baseline1(test, type_rates, pooled_p):
    """Use pooled training rate for an unseen controller type."""

    p = test["controller_type"].map(type_rates).fillna(pooled_p)

    return pd.DataFrame({
        "event_id": test["event_id"],
        "pair_id": test["pair_id"],
        "D_hat": 0.5 + p.to_numpy(dtype=float),
    })


def fit_baseline2(train):
    """Choose h_star to maximise balanced accuracy on labelled training pairs."""

    train_lab = labelled(train)

    train_lab = train_lab[
        train_lab["h_prefall"].notna()
        & train_lab["v_prefall"].ge(2.0)
    ].copy()

    if train_lab.empty or train_lab[LABEL_COL].nunique() != 2:
        raise ValueError(
            "Baseline 2 needs labelled training pairs from both classes."
        )

    h = train_lab["h_prefall"].to_numpy(dtype=float)
    y = train_lab[LABEL_COL].to_numpy(dtype=int)

    values = np.sort(np.unique(h))

    # Candidate thresholds include the two extreme classifications
    # and every midpoint between consecutive distinct headways.
    candidates = np.concatenate([
        [np.nextafter(values[0], -np.inf)],
        (values[:-1] + values[1:]) / 2.0,
        [np.nextafter(values[-1], np.inf)],
    ])

    scores = np.array([
        balanced_accuracy_score(y, h < threshold)
        for threshold in candidates
    ])

    best_score = float(scores.max())
    best_thresholds = candidates[np.isclose(scores, best_score)]

    # Preregistered tie rule: middle of the tied threshold range.
    h_star = float(
        (best_thresholds.min() + best_thresholds.max()) / 2.0
    )

    return h_star, best_score, len(train_lab)


def predict_baseline2(test, h_star):
    """D_hat = h_star / h. Short headway predicts growth."""

    valid = (
        test["h_prefall"].notna()
        & test["v_prefall"].ge(2.0)
        & test["h_prefall"].gt(0)
    )

    usable = test.loc[valid].copy()

    return pd.DataFrame({
        "event_id": usable["event_id"],
        "pair_id": usable["pair_id"],
        "D_hat": h_star / usable["h_prefall"].to_numpy(dtype=float),
    })


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_parquet(DATA)

    required = {
        "event_id", "pair_id", "split", "controller_type",
        "label", "D", "scored", "h_prefall", "v_prefall",
        "vehicle", "setting",
    }

    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Dataset is missing columns: {sorted(missing)}")

    if df.duplicated(KEY).any():
        raise ValueError("Duplicate event_id/pair_id rows in dataset.")

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    # Fit both baselines using training data only.
    type_rates, pooled_p = fit_baseline1(train)
    h_star, train_bacc, b2_train_n = fit_baseline2(train)

    # Predict only test pairs eligible for evaluation.
    test_eval = test[
        test["scored"].astype(bool) & test["D"].notna()
    ].copy()

    pred1 = predict_baseline1(test_eval, type_rates, pooled_p)
    pred2 = predict_baseline2(test_eval, h_star)

    # Baseline 2 must have a prediction for every eligible test pair.
    if len(pred2) != len(test_eval):
        raise ValueError(
            "Some scored test pairs have invalid headway/speed for "
            "Baseline 2. Check the preregistered speed exclusion."
        )

    # Use the existing amended Pass 1 evaluation.
    scores1 = score_v2(pred1, test_eval)
    scores2 = score_v2(pred2, test_eval)

    OUT.mkdir(parents=True, exist_ok=True)

    pred1.to_csv(OUT / "baseline1_predictions_test.csv", index=False)
    pred2.to_csv(OUT / "baseline2_predictions_test.csv", index=False)

    scores1.to_csv(OUT / "baseline1_scores_test.csv")
    scores2.to_csv(OUT / "baseline2_scores_test.csv")

    metadata = {
        "dataset": str(DATA.relative_to(ROOT)),
        "fit_split": "train",
        "evaluation_split": "test",
        "baseline1": {
            "type_growth_rates": {
                str(k): float(v) for k, v in type_rates.items()
            },
            "pooled_growth_rate": pooled_p,
            "formula": "D_hat = 0.5 + p",
        },
        "baseline2": {
            "h_star": h_star,
            "training_balanced_accuracy": train_bacc,
            "training_pairs_used": b2_train_n,
            "formula": "D_hat = h_star / h_prefall",
            "minimum_follower_speed_mps": 2.0,
        },
        "test_pairs": len(test_eval),
    }

    with open(OUT / "fit_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nBaseline 1: controller type only")
    print("Growth rates:", type_rates)
    print("Pooled growth rate:", pooled_p)
    print(scores1)

    print("\nBaseline 2: short headway")
    print("h_star:", h_star)
    print("Training balanced accuracy:", train_bacc)
    print(scores2)

    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
