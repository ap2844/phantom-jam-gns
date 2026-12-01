"""Reproduce the historical AstaZero paired audit from the original DL.zip.

Usage: py final_test_audit.py PATH_TO_DL_ZIP --output final_test_audit.json
Requires numpy, pandas, pyarrow and scipy. No checkpoints are opened.
"""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


KEY = ["event_id", "pair_id"]
NUMERIC = ["D_hat", "speed_rmse", "gap_rmse"]
FLAGS = ["failed", "non_positive_gap", "still_falling"]
METRICS = ["spearman", "MAE", "speed_RMSE_mps", "gap_RMSE_m", "nonpositive_fraction"]
BASELINE = "cf-stability MLP"
SOURCES = {"U-roll": 1, "V-ft": 6, "U-ft": 7, "U-ft-x4": 7, "cf-MLP-jac": 5, "cf-V-ft": 11}
COMPARISONS = [
    ("V-ft", BASELINE), ("U-roll", BASELINE), ("V-ft", "U-roll"), ("V-ft", "U-ft"),
    ("V-ft", "U-ft-x4"), ("V-ft", "cf-MLP-jac"), ("U-roll", "cf-MLP-jac"), ("V-ft", "cf-V-ft"),
    ("U-ft", "U-roll"), ("U-ft-x4", "U-roll"),
]


def keys(frame, source):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"{source}: missing or duplicate event/pair key")
    return pd.MultiIndex.from_frame(frame[KEY])


def load_predictions(data, source, events):
    test = events.loc[events.split.eq("test") & events.scored].set_index(KEY)
    raw = (pd.DataFrame(json.loads(data)) if source.endswith(".json")
           else pd.read_csv(io.BytesIO(data), float_precision="round_trip"))
    raw_keys = keys(raw, source)
    expected = test.index if source.endswith(".json") else events.set_index(KEY).index
    only_in_expected = expected.difference(raw_keys)
    only_in_prediction = raw_keys.difference(expected)
    if len(only_in_expected) or len(only_in_prediction):
        raise ValueError(f"{source}: missing {list(only_in_expected)} or unexpected {list(only_in_prediction)} keys")
    predictions = raw.set_index(KEY).loc[test.index]
    if not source.endswith(".json") and "/stage11/" not in source and not {"split", "D", "scored", "controller_type"}.issubset(predictions):
        raise ValueError(f"{source}: expected recorded metadata")
    checks = {}
    for name in ("D", "label", "split", "scored", "controller_type", "follower_vehicle", "run_id"):
        if name in predictions:
            if name == "D":
                checks["max_abs_D_delta"] = float(np.abs(predictions[name] - test[name]).max())
                np.testing.assert_allclose(predictions[name], test[name], rtol=0, atol=1e-12)
            else:
                if not predictions[name].eq(test[name]).all():
                    raise ValueError(f"{source}: mismatched {name}")
                checks[name] = "exact"
    for name in FLAGS:
        if predictions[name].isna().any() or not pd.api.types.is_bool_dtype(predictions[name]):
            raise ValueError(f"{source}: invalid {name} flag")
    failures = {
        "failed": int(predictions.failed.sum()),
        "nonfinite": {name: int((~np.isfinite(predictions[name])).sum()) for name in NUMERIC},
        "nonempty_failure_reason": int(predictions.failure_reason.fillna("").ne("").sum()),
    }
    if failures["failed"] or any(failures["nonfinite"].values()) or failures["nonempty_failure_reason"]:
        raise ValueError(f"{source}: failed or nonfinite scored prediction {failures}")
    return predictions, {
        "n_source_rows": len(raw), "n_scored_test_rows": len(predictions),
        "n_extra_known_non_test_rows": len(raw) - len(predictions),
        "n_missing_keys": len(only_in_expected), "n_unexpected_keys": len(only_in_prediction),
        "n_duplicate_keys": 0, "verified_source_metadata": checks, "recorded_target_source": "events_v4 keyed join", **failures,
    }


def correlation(y, x):
    y_rank = rankdata(y)
    x_rank = rankdata(x)
    if len(y) < 2 or np.ptp(y_rank) == 0 or np.ptp(x_rank) == 0:
        return np.nan
    return float(np.corrcoef(y_rank, x_rank)[0, 1])


def scores(target, columns):
    return np.array([correlation(target, columns[:, 0]),
                     np.mean(np.abs(target - columns[:, 0])), *columns[:, 1:].mean(axis=0)])


def as_metrics(values, compare_flags=True):
    names = METRICS if compare_flags else METRICS[:-1]
    return {name: float(value) if np.isfinite(value) else None for name, value in zip(names, values)}


def as_columns(prediction):
    return prediction[[*NUMERIC, "non_positive_gap"]].to_numpy(dtype=float)


def exact_swap(y, left, right, groups):
    group_names, codes = np.unique(groups, return_inverse=True)
    patterns = list(itertools.product((False, True), repeat=len(group_names)))
    null = np.stack([
        scores(y, np.where(mask, right, left)) - scores(y, np.where(mask, left, right))
        for swap in patterns
        for mask in [np.asarray(swap)[codes, None]]
    ])
    observed = null[0]
    extreme = np.count_nonzero(np.abs(null) + 1e-12 >= np.abs(observed), axis=0)
    return group_names, patterns, null, extreme


def exact_run_bootstrap(y, left, right, runs):
    run_names = np.unique(runs)
    run_rows = [np.flatnonzero(runs == run) for run in run_names]
    samples = list(itertools.product(range(len(run_names)), repeat=len(run_names)))
    result = []
    for sample in samples:
        i = np.concatenate([run_rows[j] for j in sample])
        result.append(scores(y[i], left[i]) - scores(y[i], right[i]))
    return samples, np.asarray(result)


def summarize_predictions(frame, model):
    prediction = frame.loc[:, [*NUMERIC, *FLAGS]]
    y = frame.D.to_numpy()
    effect = scores(y, as_columns(prediction))
    return {
        "metrics": as_metrics(effect),
        "flag_definition": ("single HPC seed replay" if model == BASELINE else
                            "per-pair OR across fits" if frame.attrs.get("ensemble") else "single fit replay"),
        "n_nonpositive": int(prediction.non_positive_gap.sum()),
        "n_still_falling": int(prediction.still_falling.sum()),
        "nonpositive_events": [
            {"event_id": e, "pair_id": int(p)} for e, p in prediction.index[prediction.non_positive_gap]
        ],
        "n_failed": int(prediction.failed.sum()),
        "n_pairs": len(frame),
    }


def by_group(target, left, right, group, compare_flags):
    return {
        value: {
            "n_pairs": int(index.sum()),
            "left": as_metrics(scores(target[index], left[index]), compare_flags),
            "right": as_metrics(scores(target[index], right[index]), compare_flags),
            "difference": as_metrics(scores(target[index], left[index]) - scores(target[index], right[index]), compare_flags),
        }
        for value in np.unique(group)
        for index in [group == value]
    }


def compare(test, left, right, compare_flags):
    y = test.D.to_numpy()
    runs = test.run_id.to_numpy()
    days = test.date.astype(str).to_numpy()
    results = {}
    for label, groups in (("run_swap", runs), ("day_swap", days)):
        names, assignments, null, extreme = exact_swap(y, left, right, groups)
        results[label] = {
            "unit_order": names.tolist(), "n_assignments": len(assignments),
            "assignments": [list(x) for x in assignments],
            "null_difference": [as_metrics(line, compare_flags) for line in null],
            "two_sided_extreme_count": {name: int(value) for name, value in
                                        as_metrics(extreme, compare_flags).items()},
            "two_sided_p": as_metrics(extreme / len(assignments), compare_flags),
        }
    samples, boot = exact_run_bootstrap(y, left, right, runs)
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    results["run_bootstrap"] = {
        "n_ordered_resamples": len(samples), "resample_indices": [list(s) for s in samples],
        "unit_order": np.unique(runs).tolist(), "percentile_95_low": as_metrics(lo, compare_flags),
        "percentile_95_high": as_metrics(hi, compare_flags),
        "resample_difference": [as_metrics(row, compare_flags) for row in boot],
    }
    return {
        "left": as_metrics(scores(y, left), compare_flags),
        "right": as_metrics(scores(y, right), compare_flags),
        "difference": as_metrics(scores(y, left) - scores(y, right), compare_flags),
        "by_run": by_group(y, left, right, runs, compare_flags),
        "by_controller": by_group(y, left, right, test.controller_type.to_numpy(), compare_flags),
        "by_day": by_group(y, left, right, days, compare_flags),
        "leave_one_run_out": {
            run: as_metrics(scores(y[i], left[i]) - scores(y[i], right[i]), compare_flags)
            for run in np.unique(runs) for i in [runs != run]
        },
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("final_test_audit.json"))
    args = parser.parse_args()
    source_hashes = {}
    model_files = {}
    verification = {}
    models = {}
    pairs = {}
    baseline_artifacts = "Inputs/hpc_runs/baseline5_cf_stability_mlp"
    with ZipFile(args.archive) as archive:
        def read(subpath):
            member = "DL/work/" + subpath
            blob = archive.read(member)
            source_hashes[member] = hashlib.sha256(blob).hexdigest()
            return blob

        events = pd.read_parquet(io.BytesIO(read("Data/processed/astazero/events_v4.parquet")))
        keys(events, "events_v4")
        test = events.loc[events.split.eq("test") & events.scored].set_index(KEY)
        if len(test) != 84 or test.index.get_level_values("event_id").nunique() != 21 or test.run_id.nunique() != 4:
            raise ValueError("Unexpected scored historical test cohort")
        if not np.isfinite(test.D).all():
            raise ValueError("Missing or nonfinite recorded test D")
        expected_label = np.select([test.D.ge(1.05), test.D.le(0.95)], [1.0, 0.0], default=np.nan)
        np.testing.assert_array_equal(test.label.to_numpy(), test.label_105.to_numpy())
        np.testing.assert_array_equal(test.label.to_numpy(), expected_label)
        for path in ["Results/FINAL_REPORT.md", "Results/stage6/STAGE6_REPORT.md",
                     "Results/stage6/paired_vs_cf_baseline.json", "Results/stage7/summary.md",
                     "Results/stage11/STAGE11_REPORT.md", "Src/phantomjam/events_v4.py",
                     "Configs/stage5/candidates.toml", "Configs/stage6/candidates.toml", "Configs/stage7/controls.toml",
                     "Src/phantomjam/stage1/evaluate.py", "Src/phantomjam/stage11/summarize.py",
                     "Src/phantomjam/stage0/comparators.py"]:
            read(path)
        budget = pd.read_csv(io.BytesIO(read("Results/stage7/steps_summary.csv"))).to_dict("records")

        external = read("Inputs/cf_baseline_predictions.json")
        if external != read(f"{baseline_artifacts}/predictions.json"):
            raise ValueError("Supplied comparator differs from archived HPC prediction export")
        manifest = json.loads(read(f"{baseline_artifacts}/manifest.json"))
        evaluation = json.loads(read(f"{baseline_artifacts}/evaluation.json"))
        baseline = {
            "architecture": manifest["architecture"], "fit_seed": manifest["seed"],
            "per_type": manifest["configuration"]["per_type"],
            "objective": manifest["objective"], "HPC_predictions_exact_bytes_match": True,
            "numeric_evaluation_pooled": {name: evaluation["scores"][0][name] for name in ("spearman", "mae")},
            "scope": "one supplied unconstrained controller-type model fit; cf-MLP-jac is separately trained",
        }
        model_files[BASELINE] = {"ensemble": "Inputs/cf_baseline_predictions.json"}
        for model, stage in SOURCES.items():
            model_files[model] = {member: f"Results/stage{stage}/predictions/{model}_{member}.csv"
                                  for member in ["ensemble", *(f"seed{i}" for i in range(5))]}

        for model, file_map in model_files.items():
            pairs[model] = {}
            models[model] = {}
            verification[model] = {}
            for kind, member in file_map.items():
                prediction, verification[model][kind] = load_predictions(read(member), member, events)
                pair_data = test.join(prediction[[*NUMERIC, *FLAGS]], validate="one_to_one")
                pair_data.attrs["ensemble"] = kind == "ensemble" and model != BASELINE
                pairs[model][kind] = pair_data
                models[model][kind] = summarize_predictions(pair_data, model)
            if model == BASELINE:
                metrics = models[model]["ensemble"]["metrics"]
                np.testing.assert_allclose(
                    [metrics["spearman"], metrics["MAE"]], [baseline["numeric_evaluation_pooled"]["spearman"],
                                                            baseline["numeric_evaluation_pooled"]["mae"]],
                    rtol=0, atol=1e-10,
                )
                continue
            seeds = [pairs[model][f"seed{i}"] for i in range(5)]
            ensemble = pairs[model]["ensemble"]
            numeric_mean = np.stack([s[NUMERIC].to_numpy() for s in seeds]).mean(axis=0)
            any_flag = np.stack([s[FLAGS].to_numpy() for s in seeds]).any(axis=0)
            np.testing.assert_allclose(ensemble[NUMERIC].to_numpy(), numeric_mean, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(ensemble[FLAGS].to_numpy(), any_flag)
            verification[model]["ensemble_aggregation"] = {
                "max_abs_numeric_mean_difference": dict(zip(NUMERIC, np.max(
                    np.abs(ensemble[NUMERIC].to_numpy() - numeric_mean), axis=0).tolist())),
                "any_seed_flags_exact": True,
                "test_flag_sum_across_seeds": {name: int(sum(s[name].sum() for s in seeds)) for name in FLAGS},
            }
    for model, kind_map in model_files.items():
        model_files[model] = {kind: "DL/work/" + path for kind, path in kind_map.items()}

    contrasts = {}
    y = test.D.to_numpy()
    for left, right in COMPARISONS:
        compare_flags = BASELINE not in (left, right)
        one = as_columns(pairs[left]["ensemble"])
        two = as_columns(pairs[right]["ensemble"])
        result = compare(test, one, two, compare_flags)
        result["nonpositive_inference"] = (
            "Both ensembles use the OR across exactly five fits" if compare_flags else
            "Omitted: the archived HPC comparator is one fit and the other flag is the OR across five fits")
        result["per_seed_difference_descriptive"] = {
            f"seed{i}": as_metrics(scores(y, as_columns(pairs[left][f"seed{i}"])) -
                                  scores(y, as_columns(pairs[right]["ensemble" if right == BASELINE else f"seed{i}"])))
            for i in range(5)
        }
        contrasts[f"{left} minus {right}"] = result
    report = {
        "method": {"difference": "left minus right", "key": KEY, "held_out_status": "development-informed historical test",
                   "spearman": "pooled Pearson correlation of midranks, recomputed for each assignment/resample",
                   "MAE": "pooled mean abs(D_hat - D)", "RMSE": "mean of per-pair trajectory RMSE",
                   "exact_p": "two-sided proportion with absolute null statistic >= absolute observed statistic",
                   "bootstrap": "enumerate all ordered whole-run bootstrap draws; linear percentiles; 4 clusters",
                   "sensitivity": "swap all model outputs within each recording day; 2 clusters",
                   "inference_scope": "paired exchangeability within independent blocks is an assumption; seed effects are descriptive"},
        "cohort": {"n_pairs": len(test), "n_events": test.index.get_level_values("event_id").nunique(),
                   "n_runs": test.run_id.nunique(), "n_days": test.date.nunique(),
                   "by_run": [{'run_id': run, 'n_pairs': len(frame),
                               'n_events': frame.index.get_level_values('event_id').nunique(),
                               'controller_type': frame.controller_type.iloc[0], 'day': str(frame.date.iloc[0])}
                              for run, frame in test.groupby("run_id")],
                   "recorded_class_counts": {"growing": int(test.label.eq(1).sum()),
                                             "dying": int(test.label.eq(0).sum()),
                                             "classification_deadband": int(test.label.isna().sum())},
                   "n_unscored_test_pairs": int((events.split.eq("test") & ~events.scored).sum()),
                   "verified_finite_recorded_D": True, "verified_recorded_label_matches_1.05_0.95_deadband": True},
        "source_member_sha256": source_hashes, "model_files": model_files, "comparator_identity": baseline,
        "verification": verification, "model_results": models, "comparisons": contrasts,
        "stage7_gradient_step_summary": budget,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
