"""Verify the historical and same-information AstaZero comparisons from DL.zip."""

import argparse
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["event_id", "pair_id"]
MODEL_PATHS = {
    "U-roll": ("stage1", "stage4/cv"),
    "V-ft": ("stage6", "stage6/cv"),
    "cf-MLP-jac": ("stage5", "stage11/cv"),
    "cf-V-ft": ("stage11", "stage11/cv"),
    "IDM-veh": ("stage11", "stage11/cv"),
    "IDM-type": ("stage11", "stage11/cv"),
    "U-ft": ("stage7", "stage7/cv"),
    "U-ft-x4": ("stage7", "stage7/cv"),
    "U-roll-T-HPC": ("stage8", None),
    "V-ft-T-HPC": ("stage8", None),
    "U-roll-T-local": ("stage9", None),
    "V-ft-T-local": ("stage9", None),
}
CONTRASTS = [
    ("V-ft", "cf-stability"),
    ("V-ft", "cf-V-ft"),
    ("V-ft", "IDM-veh"),
    ("V-ft", "U-roll"),
    ("V-ft", "U-ft"),
    ("V-ft", "U-ft-x4"),
    ("U-roll", "cf-stability"),
    ("U-roll", "cf-MLP-jac"),
    ("U-roll", "IDM-type"),
    ("cf-V-ft", "cf-MLP-jac"),
    ("IDM-veh", "IDM-type"),
    ("V-ft-T-HPC", "cf-stability"),
    ("V-ft-T-local", "cf-stability"),
]
BOOTSTRAP_CONTRASTS = {
    ("V-ft", "cf-stability"),
    ("V-ft", "cf-V-ft"),
    ("V-ft", "IDM-veh"),
    ("V-ft", "U-roll"),
    ("V-ft", "U-ft"),
    ("V-ft", "U-ft-x4"),
    ("V-ft-T-HPC", "cf-stability"),
    ("V-ft-T-local", "cf-stability"),
    ("U-roll", "cf-stability"),
    ("U-roll", "cf-MLP-jac"),
    ("U-roll", "IDM-type"),
    ("cf-V-ft", "cf-MLP-jac"),
    ("IDM-veh", "IDM-type"),
}


def read_csv(archive, relative_path):
    return pd.read_csv(io.BytesIO(archive.read("DL/work/" + relative_path)), float_precision="round_trip")


def prediction(archive, model, split, seed="ensemble"):
    if model == "cf-stability":
        return pd.DataFrame(json.loads(archive.read("DL/work/Inputs/cf_baseline_predictions.json")))
    stage = MODEL_PATHS[model][int(split == "cv")]
    ident = model.removesuffix("-HPC").removesuffix("-local")
    return read_csv(archive, f"Results/{stage}/predictions/{ident}_{seed}.csv")


def align(events, pred, *, exact_keys=False):
    indexed = pred.set_index(KEY)
    if not indexed.index.is_unique:
        raise ValueError("Duplicate prediction keys")
    key = pd.MultiIndex.from_frame(events[KEY])
    if not key.isin(indexed.index).all():
        raise ValueError("Prediction keys are missing")
    if exact_keys and len(indexed) != len(key):
        raise ValueError("Prediction file has unexpected keys")
    aligned = indexed.reindex(key).reset_index()
    if not np.isfinite(aligned.D_hat).all():
        raise ValueError("Non-finite required predictions")
    return aligned


def spearman(y, pred):
    yrank, prank = (pd.Series(vector).rank(method="average").to_numpy() for vector in (y, pred))
    return float(np.corrcoef(yrank, prank)[0, 1])


def effects(y, a, b):
    return np.array([spearman(y, a) - spearman(y, b), np.mean(abs(a - y) - abs(b - y))])


def exact_run_swaps(events, a, b):
    y = events.D.to_numpy()
    run_codes, run_names = pd.factorize(events.run_id, sort=True)
    observed = effects(y, a, b)
    null = []
    for decisions in itertools.product((False, True), repeat=len(run_names)):
        swap = np.asarray(decisions)[run_codes]
        null.append(effects(y, np.where(swap, b, a), np.where(swap, a, b)))
    null = np.asarray(null)
    test_names = ("spearman_diff", "mae_diff")
    result = {k: float(v) for k, v in zip(test_names, observed)}
    result["run_effects"] = {
        name: effects(y[run_codes == i], a[run_codes == i], b[run_codes == i]).tolist()
        for i, name in enumerate(run_names)
    }
    result["p_two_sided"] = dict(zip(
        test_names, (abs(null) >= abs(observed) - 1e-12).mean(axis=0).tolist()
    ))
    result["p_greater"] = dict(zip(
        test_names, (null >= observed - 1e-12).mean(axis=0).tolist()
    ))
    result["p_less"] = dict(zip(
        test_names, (null <= observed + 1e-12).mean(axis=0).tolist()
    ))
    result["support_size"] = len(null)
    return result


def event_intervals(events, a, b):
    strata = {}
    for _, positions in events.groupby("event_id", sort=True, observed=True).indices.items():
        rows = events.iloc[positions]
        label = tuple(tuple(sorted(rows[col].astype(str).unique())) for col in ("vehicle", "setting"))
        strata.setdefault(label, []).append(positions)
    rng = np.random.default_rng(0)
    y = events.D.to_numpy()
    draws = []
    for _ in range(1000):
        index = np.concatenate([
            positions[i] for _, positions in sorted(strata.items())
            for i in rng.choice(len(positions), size=len(positions), replace=True)
        ])
        draws.append(effects(y[index], a[index], b[index]))
    interval = np.quantile(draws, [0.025, 0.975], axis=0).T
    return {"spearman_diff": interval[0].tolist(), "mae_diff": interval[1].tolist()}


def metrics(events, predictions):
    y, pred = events.D.to_numpy(), predictions.D_hat.to_numpy()
    return {
        "rho": spearman(y, pred),
        "mae": float(np.abs(y - pred).mean()),
        "collisions_in_prediction_file": int(predictions.non_positive_gap.sum()),
        "mean_gap_rmse": float(predictions.gap_rmse.mean()),
        "mean_speed_rmse": float(predictions.speed_rmse.mean()),
    }


def verify(archive):
    member_names = archive.namelist()
    events = pd.read_parquet(io.BytesIO(archive.read("DL/work/Data/processed/astazero/events_v4.parquet")))
    valid = events[events.scored & events.D.notna()]
    if valid.duplicated(KEY).any():
        raise ValueError("Duplicate score keys in event table")
    test, dev = valid[valid.split.eq("test")], valid[valid.split.isin(["train", "val"])]
    cohorts = {"dev": dev, "cv": dev, "test": test}
    result = {
        "stage3_members": [name for name in member_names if name.startswith("DL/work/Results/stage3/")],
        "stage12_non_smoke_members": [
            name for name in member_names if name.startswith("DL/work/Results/stage12/")
            and not name.startswith("DL/work/Results/stage12/_smoke/")
        ],
        "stage13_or_later_result_members": [
            name for name in member_names if name.startswith("DL/work/Results/stage")
            and name.split("/")[3][5:].isdigit() and int(name.split("/")[3][5:]) >= 13
        ],
        "test_dev_shared_runs": sorted(set(test.run_id) & set(dev.run_id)),
        "cohorts": {},
    }
    for split, cohort in cohorts.items():
        names = [name for name, paths in MODEL_PATHS.items() if split != "cv" or paths[1] is not None]
        if split == "test":
            names.append("cf-stability")
        context = {
            "pairs": len(cohort),
            "event_count": cohort.event_id.nunique(),
            "runs_by_controller": {
                str(controller): group.groupby("run_id", observed=True).size().to_dict()
                for controller, group in cohort.groupby("controller_type", observed=True)
            },
            "metrics": {},
            "contrasts": {},
        }
        result["cohorts"][split] = context
        frames = {
            name: align(cohort, prediction(archive, name, split), exact_keys=name == "cf-stability")
            for name in names
        }
        for name, frame in frames.items():
            context["metrics"][name] = metrics(cohort, frame)
            if name != "cf-stability":
                seeds = range(1 if name.startswith("IDM") else 5)
                context["metrics"][name]["collision_counts_by_seed"] = [
                    int(align(cohort, prediction(archive, name, split, f"seed{seed}")).non_positive_gap.sum())
                    for seed in seeds
                ]
            if name in ["V-ft", "cf-V-ft", "U-roll", "cf-MLP-jac", "IDM-veh", "IDM-type", "cf-stability"]:
                context["metrics"][name]["by_controller"] = {
                    str(controller): metrics(cohort.iloc[indices], frame.iloc[indices])
                    for controller, indices in cohort.groupby("controller_type", observed=True).indices.items()
                }
        for a, b in CONTRASTS:
            if a not in frames or b not in frames:
                continue
            a_pred, b_pred = frames[a].D_hat.to_numpy(), frames[b].D_hat.to_numpy()
            diff = effects(cohort.D.to_numpy(), a_pred, b_pred)
            comparison = {"spearman_diff": float(diff[0]), "mae_diff": float(diff[1])}
            if split == "test":
                # For these historical comparisons, the run-swap distribution assumes
                # exchangeability of the prediction labels within each run under the null.
                comparison.update(exact_run_swaps(cohort, a_pred, b_pred))
            if (a, b) in BOOTSTRAP_CONTRASTS:
                comparison["event_bootstrap_95pct"] = event_intervals(cohort, a_pred, b_pred)
            context["contrasts"][f"{a} minus {b}"] = comparison
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        result = verify(archive)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
