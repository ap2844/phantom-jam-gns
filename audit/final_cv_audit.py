"""Reproduce the archived development CV metrics and conditional cluster sensitivities.

Usage: py final_cv_audit.py "path/to/DL.zip" --output final_cv_audit.json
Requires NumPy, pandas, SciPy and a pandas Parquet engine. Reads only archive data.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
import tomllib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


KEY = ["event_id", "pair_id"]
EVENTS = "Data/processed/astazero/events_v4.parquet"
BASELINE = "Inputs/cf_baseline_predictions.json"
FOLDS = "Results/stage4/cv/fold_table.csv"
PAIRS = "Data/processed/astazero/pairs.parquet"
SPLIT = "Configs/splits/by_run_time_blocks.toml"
MODELS = {
    "U-roll": (4, 5),
    "V-ft": (6, 5),
    "U-ft": (7, 5),
    "U-ft-x4": (7, 5),
    "cf-MLP-jac": (11, 5),
    "cf-V-ft": (11, 5),
    "IDM-type": (11, 1),
    "IDM-veh": (11, 1),
}
COMPARISONS = [
    ("V-ft", "cf-MLP-jac"),
    ("V-ft", "cf-V-ft"),
    ("V-ft", "U-roll"),
    ("V-ft", "U-ft"),
    ("V-ft", "U-ft-x4"),
    ("V-ft", "IDM-veh"),
    ("U-roll", "cf-MLP-jac"),
    ("U-roll", "IDM-type"),
    ("cf-V-ft", "cf-MLP-jac"),
    ("IDM-veh", "IDM-type"),
]
TRAJECTORY = ["speed_rmse", "gap_rmse", "non_positive_gap"]
METRICS = ["spearman", "mae", "speed_rmse", "gap_rmse", "collision_rate_any_seed", "collision_rate_per_seed"]


class Archive:
    def __init__(self, path):
        self.zip = ZipFile(path)
        self.sources = {}

    def read(self, path):
        member = "DL/work/" + path
        data = self.zip.read(member)
        self.sources[member] = hashlib.sha256(data).hexdigest()
        return data

    def csv(self, path):
        return pd.read_csv(io.BytesIO(self.read(path)))

    def manifests(self, stage, model):
        prefix = f"DL/work/Results/stage{stage}/cv/runs/{model}/"
        members = [p for p in self.zip.namelist() if p.startswith(prefix) and p.endswith("/manifest.json")]
        design = Counter()
        for path in members:
            manifest = json.loads(self.read(path.removeprefix("DL/work/")))
            label = tuple(str(manifest.get(field, "")) for field in
                          ("cv_fold", "cv_kind", "cv_sub", "validation_source"))
            design[label] += 1
        return [{"fold": f, "kind": k, "sub": s, "validation_source": v, "count": n}
                for (f, k, s, v), n in sorted(design.items())]


def unique(frame, description):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"Null or duplicate pair keys in {description}")
    return frame.set_index(KEY)


def keys_as_records(index):
    return [{"event_id": event, "pair_id": int(pair)} for event, pair in index]


def failure_counts(pred):
    finite = np.isfinite(pred["D_hat"].to_numpy(float))
    flagged = pred["failed"].eq(True).to_numpy()
    reasons = pred.loc[flagged | ~finite, "failure_reason"].fillna("").value_counts().to_dict()
    return {
        "n": len(pred),
        "failed": int(flagged.sum()),
        "nonfinite_D_hat": int((~finite).sum()),
        "nonfinite_speed_rmse": int((~np.isfinite(pred["speed_rmse"].to_numpy(float))).sum()),
        "nonfinite_gap_rmse": int((~np.isfinite(pred["gap_rmse"].to_numpy(float))).sum()),
        "collisions": int(pred["non_positive_gap"].eq(True).sum()),
        "still_falling": int(pred["still_falling"].eq(True).sum()),
        "failure_reason_counts": reasons,
        "discarded_rank_keys": keys_as_records(pred.index[flagged | ~finite]),
    }


def prediction_set(archive, stage, model, seeds, dev, required):
    ensemble_path = f"Results/stage{stage}/cv/predictions/{model}_ensemble.csv"
    paths = [ensemble_path, *(ensemble_path.replace("_ensemble", f"_seed{i}") for i in range(seeds))]
    all_predictions = []
    coverage = {}
    for path in paths:
        pred = unique(archive.csv(path), path)
        missing_all = dev.index.difference(pred.index)
        unknown = pred.index.difference(dev.index)
        if len(missing_all) or len(unknown):
            raise ValueError(f"{path} has {len(missing_all)} missing and {len(unknown)} unexpected development keys")
        expected = dev.loc[pred.index]
        for shared in ["controller_type", "follower_vehicle", "split", "scored"]:
            if shared in pred and not np.array_equal(expected[shared].to_numpy(), pred[shared].to_numpy()):
                raise ValueError(f"{path} disagrees with the frozen {shared} column")
        if "D" in pred and not np.allclose(expected.D, pred.D, equal_nan=True, atol=1e-10, rtol=0):
            raise ValueError(f"{path} disagrees with the frozen observed D")
        coverage[path] = {"all_development_rows": failure_counts(pred), "required_rows": failure_counts(pred.loc[required.index])}
        all_predictions.append(pred.loc[required.index])
    ensemble, *seed_frames = all_predictions
    checks = {}
    for col in ("D_hat", "speed_rmse", "gap_rmse", "non_positive_gap"):
        seed_stack = np.stack([p[col].to_numpy(float) for p in seed_frames])
        expected = seed_stack.any(axis=0) if col == "non_positive_gap" else seed_stack.mean(axis=0)
        observed = ensemble[col].to_numpy(float)
        checks[col] = bool(np.allclose(observed, expected, equal_nan=True, atol=1e-10, rtol=0))
    ensemble = ensemble.copy()
    ensemble["seed_collision_rate"] = np.stack(
        [p["non_positive_gap"].to_numpy(float) for p in seed_frames]).mean(axis=0)
    return ensemble, seed_frames, coverage, checks


def matrix(pred):
    return pred[["D_hat", *TRAJECTORY, "seed_collision_rate"]].to_numpy(float)


def rank_deviation(values):
    ranks = rankdata(values)
    return ranks - ranks.mean()


def correlation(first, second):
    if len(first) < 2:
        return np.nan
    a = rank_deviation(first)
    b = rank_deviation(second)
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return np.dot(a, b) / denominator if denominator else np.nan


def compare(target, a, b, keep_a, keep_b):
    rank_mask = keep_a & keep_b
    paired_target = target[rank_mask]
    stats = np.full((2, len(METRICS)), np.nan)
    for i, pred in enumerate((a, b)):
        matched = pred[rank_mask, 0]
        if len(matched):
            stats[i, :2] = [correlation(paired_target, matched), np.abs(paired_target - matched).mean()]
    for low, high in ((1, 3), (3, 5)):
        for column in range(low, high):
            both = np.isfinite(a[:, column]) & np.isfinite(b[:, column])
            if both.any():
                stats[:, column + 1] = [a[both, column].mean(), b[both, column].mean()]
    return stats


def extract(pred):
    return matrix(pred), (~pred.failed.eq(True) & np.isfinite(pred.D_hat)).to_numpy()


def labeled(values):
    return dict(zip(METRICS, np.asarray(values).tolist()))


def paired_subset(event, left, right):
    a, a_ok = extract(left)
    b, b_ok = extract(right)
    estimates = compare(event.D.to_numpy(), a, b, a_ok, b_ok)
    return {"pairs_expected": len(event), "events": int(event.event_id.nunique()),
            "pairs_paired_D": int((a_ok & b_ok).sum()),
            "speed_pairs": int((np.isfinite(a[:, 1]) & np.isfinite(b[:, 1])).sum()),
            "gap_pairs": int((np.isfinite(a[:, 2]) & np.isfinite(b[:, 2])).sum()),
            "left_collision_pairs_any_seed": int((a[:, 3] == 1).sum()),
            "right_collision_pairs_any_seed": int((b[:, 3] == 1).sum()),
            "left": labeled(estimates[0]), "right": labeled(estimates[1]), "difference": labeled(estimates[0] - estimates[1])}


def labeled_swaps(event, left, right, cluster):
    target = event.D.to_numpy()
    a, a_ok = extract(left)
    b, b_ok = extract(right)
    codes, groups = pd.factorize(event[cluster], sort=True)
    distribution = []
    for flags in itertools.product([False, True], repeat=len(groups)):
        flip = np.asarray(flags)[codes]
        estimates = compare(target, np.where(flip[:, None], b, a), np.where(flip[:, None], a, b),
                            np.where(flip, b_ok, a_ok), np.where(flip, a_ok, b_ok))
        distribution.append(estimates[0] - estimates[1])
    draws = np.asarray(distribution)
    observed = draws[0]
    finite = np.isfinite(draws)
    extremes = (np.abs(draws) >= np.abs(observed) - 1e-12) & finite
    counts = extremes.sum(axis=0)
    p = [count / len(draws) if ok and n_finite == len(draws) else None
         for count, ok, n_finite in zip(counts, np.isfinite(observed), finite.sum(axis=0))]
    return {"cluster_id": cluster, "groups": groups.tolist(), "allocations": len(draws),
            "extreme_counts_two_sided": labeled(counts), "p_two_sided": dict(zip(METRICS, p)),
            "finite_allocations": labeled(finite.sum(axis=0)),
            "rho_null": draws[:, 0].tolist()}


def run_bootstrap(event, left, right):
    target = event.D.to_numpy()
    a, a_ok = extract(left)
    b, b_ok = extract(right)
    index_blocks = [np.flatnonzero(event.run_id.eq(group).to_numpy()) for group in sorted(set(event.run_id))]
    n_runs = len(index_blocks)
    draws, weights = [], []
    for indices in itertools.combinations_with_replacement(range(n_runs), n_runs):
        ind = np.concatenate([index_blocks[i] for i in indices])
        estimates = compare(target[ind], a[ind], b[ind], a_ok[ind], b_ok[ind])
        draws.append(estimates[0] - estimates[1])
        weights.append(math.factorial(n_runs) // math.prod(math.factorial(n) for n in Counter(indices).values()))
    values, weights = np.asarray(draws), np.asarray(weights)
    assert weights.sum() == n_runs ** n_runs
    intervals = {}
    for name, values in zip(METRICS, values.T):
        finite = np.isfinite(values)
        vals = values[finite]
        order = np.argsort(vals)
        cum = np.cumsum(weights[finite][order])
        limits = vals[order][np.searchsorted(cum, cum[-1] * np.array([0.025, 0.975]))].tolist() if len(vals) else None
        intervals[name] = {"interval": limits, "finite_ordered_weight": int(cum[-1]) if len(cum) else 0}
    return {"distinct_multisets": len(draws), "ordered_resamples": int(weights.sum()), "percentile_95": intervals}


def comparison(event, left, right, left_seeds, right_seeds):
    summaries = {}
    for name, ids in {
        "all_development_rows": event.index,
        "whole_run_only_ACC_min": event.index[event.kind == "run"],
    }.items():
        data = event.loc[ids]
        a, b = left.loc[ids], right.loc[ids]
        summaries[name] = {"point": paired_subset(data, a, b),
                           "run_swap": labeled_swaps(data, a, b, "run_id"),
                           "day_swap": labeled_swaps(data, a, b, "audit_date"),
                           "run_bootstrap": run_bootstrap(data, a, b)}
    summaries["by_run"] = {
        g: paired_subset(s, left.loc[s.index], right.loc[s.index]) for g, s in event.groupby("run_id")}
    summaries["by_controller"] = {
        g: paired_subset(s, left.loc[s.index], right.loc[s.index]) for g, s in event.groupby("controller_type")}
    summaries["drop_one_run"] = {
        g: paired_subset(s, left.loc[s.index], right.loc[s.index])
        for g in sorted(event.run_id.unique()) for s in [event.loc[event.run_id != g]]}
    summaries["per_seed_matched"] = {}
    n_seeds = max(len(left_seeds), len(right_seeds))
    if n_seeds > 1:
        for seed in range(n_seeds):
            a = left_seeds[seed] if len(left_seeds) > 1 else left_seeds[0]
            b = right_seeds[seed] if len(right_seeds) > 1 else right_seeds[0]
            a = a.assign(seed_collision_rate=a["non_positive_gap"].astype(float))
            b = b.assign(seed_collision_rate=b["non_positive_gap"].astype(float))
            whole = event.index[event.kind == "run"]
            summaries["per_seed_matched"][str(seed)] = {
                "all": paired_subset(event, a, b),
                "whole_run_only_ACC_min": paired_subset(event.loc[whole], a.loc[whole], b.loc[whole]),
            }
    return summaries


def reconstructed_training_overlap(archive, event, fold):
    pairs = pd.read_parquet(io.BytesIO(archive.read(PAIRS)), columns=["run_id", "controller_type", "chunk_id", "t"])
    config = tomllib.loads(archive.read(SPLIT).decode())
    chunks = pairs.groupby(["run_id", "controller_type", "chunk_id"], observed=True).t.agg(
        start="min", end="max", rows="size").reset_index()
    chunks["split"] = "train"
    chunks.loc[chunks.run_id.isin(config["test"]), "split"] = "test"
    chunks.loc[chunks.run_id.isin(config["val"]), "split"] = "val"
    for run in config["time_blocks"]["runs"]:
        selected = chunks.run_id.eq(run)
        start, end = chunks.loc[selected, "start"].min(), chunks.loc[selected, "end"].max()
        cut = start + (1 - config["time_blocks"]["test_fraction"]) * (end - start)
        chunks.loc[selected, "split"] = "excluded"
        chunks.loc[selected & chunks.end.le(cut - config["time_blocks"]["buffer_s"]), "split"] = "train"
        chunks.loc[selected & chunks.start.ge(cut), "split"] = "test"
    fold_chunks = {}
    details = {}
    for row in fold.itertuples(index=False):
        eligible = chunks[chunks.controller_type.eq(row.controller)]
        if row.kind == "run":
            eligible = eligible[eligible.run_id != row.fold]
        train = eligible[eligible.split.eq("train")]
        if row.validation_source == "configured validation split":
            validation = eligible[eligible.split.eq("val")]
        else:
            chosen = row.validation_source.split(": ", 1)[1].split(" [", 1)[0]
            carve = train[train.run_id.eq(chosen)]
            t0, t1 = carve.start.min(), carve.end.max()
            cutoff = t0 + 0.85 * (t1 - t0)
            validation = carve[carve.start.ge(cutoff)]
            buffer = carve[carve.start.lt(cutoff) & carve.end.gt(cutoff - 60)]
            train = train.drop(index=validation.index.union(buffer.index))
        if row.kind == "event_block":
            block = event[event.run_id.eq(row.fold) & event.event_id.str.endswith("_" + row.sub)]
            lower, upper = block.window_start.min() - 60, block.foll_search_end.max() + 60
            overlapping = chunks.index[chunks.run_id.eq(row.fold) & chunks.end.ge(lower) & chunks.start.le(upper)]
            train = train.drop(index=overlapping, errors="ignore")
            held_out = validation.drop(index=overlapping, errors="ignore")
            validation = held_out if len(held_out) else validation
        if train.rows.sum() != row.train_rows or validation.rows.sum() != row.val_rows:
            raise ValueError(f"Reconstructed rows disagree with archived fold table for {row.fold}/{row.sub}")
        key = f"{row.fold}/{row.sub}"
        fold_chunks[key] = (row.controller, train.index, validation.index)
        details[key] = {
            "acceleration_training_rows_by_run": train.groupby("run_id", observed=True).rows.sum().to_dict(),
            "validation_rows_by_run": validation.groupby("run_id", observed=True).rows.sum().to_dict(),
        }
    same_controller = []
    for (a, (x, at, av)), (b, (y, bt, bv)) in itertools.combinations(fold_chunks.items(), 2):
        if x == y:
            n_rows = int(chunks.loc[at.intersection(bt), "rows"].sum())
            n_union = int(chunks.loc[at.union(bt), "rows"].sum())
            same_controller.append({
                "controller": x, "a": a, "b": b, "shared_acceleration_train_rows": n_rows,
                "acceleration_train_rows_union": n_union, "jaccard": n_rows / n_union,
                "shared_validation_rows": int(chunks.loc[av.intersection(bv), "rows"].sum()),
            })
    return {"all_fold_train_validation_counts_match_manifest_fold_table": True,
            "by_fold": details, "pairwise_within_controller": same_controller}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("final_cv_audit.json"))
    args = parser.parse_args()
    archive = Archive(args.archive)
    event = pd.read_parquet(io.BytesIO(archive.read(EVENTS)))
    event = event.assign(audit_date=event["run_id"].str.slice(0, 10))
    unique(event, EVENTS)
    dev = event[event.split.isin(["train", "val"])]
    dev = dev.set_index(KEY, drop=False)
    requested = dev[dev.scored & np.isfinite(dev.D)].copy()
    fold = archive.csv(FOLDS)
    kinds = fold.groupby("fold").kind.first()
    requested["kind"] = requested.run_id.map(kinds)
    if requested.kind.isna().any():
        raise ValueError("Some requested development pairs lack a fold type")
    report = {
        "archive": args.archive.name,
        "methods": {
            "key": KEY,
            "required": "Frozen train or val pair with scored==True and finite observed D",
            "difference_sign": "Left minus right. Spearman increases favor the left. Error and collision rate decreases favor the left.",
            "rmse": "Mean archived trajectory RMSE over keys with finite metrics for both models. Ensemble playback summaries use the arithmetic seed mean.",
            "collisions": "Any-seed collision rate summarizes pairs with at least one replay collision. Per-seed collision rate averages binary replay outcomes over all pairs and model seeds. Single-fit comparators have one deterministic replay.",
            "inference": "Conditional sensitivity of archived predictions. Whole-group label swaps re-rank pooled predictions for each assignment. The stage 4 fold training overlaps and two holdouts are same-run event blocks. Cluster percentile resampling of these fixed predictions does not capture refitting uncertainty.",
            "run_percentile": "Exact repeated-run cluster resampling with multinomial weights over all run-count multisets, pooled equal weight per pair, inverse weighted CDF at 0.025 and 0.975.",
            "seeds": "Descriptive only. No seed is a unit of inference. A deterministic comparator is reused across seeds.",
        },
        "development": {
            "all_rows": len(dev), "required_rows": len(requested),
            "nonrequired_keys": keys_as_records(dev.index.difference(requested.index)),
            "run_counts": requested.groupby(["run_id", "kind", "controller_type"]).size().rename("count").reset_index().to_dict("records"),
            "day_pair_counts": requested.audit_date.value_counts().sort_index().to_dict(),
            "fold_table": fold.to_dict("records"),
            "training_overlap": reconstructed_training_overlap(archive, event, fold),
            "test_runs_also_in_development": sorted(set(event.loc[event.split == "test", "run_id"]) & set(dev.run_id)),
        },
        "stage12_archive_state": {
            "non_smoke_non_cache_members": [x for x in archive.zip.namelist()
                                            if x.startswith("DL/work/Results/stage12/")
                                            and "/_smoke/" not in x and "/_cache/" not in x and not x.endswith("/")],
            "smoke_members": sum(x.startswith("DL/work/Results/stage12/_smoke/") for x in archive.zip.namelist()),
        },
        "models": {}, "comparisons": {},
    }
    bundles = {}
    for model, (stage, seeds) in MODELS.items():
        ensemble, seed_frames, coverage, checks = prediction_set(archive, stage, model, seeds, dev, requested)
        bundles[model] = (ensemble, seed_frames)
        report["models"][model] = {
            "n_seeds": seeds, "coverage": coverage,
            "ensemble_equals_seed_aggregation": checks,
            "fold_manifest_counts": archive.manifests(stage, model),
            "n_collision_replays_on_required_keys": sum(int(x.non_positive_gap.eq(True).sum()) for x in seed_frames),
        }
    for a, b in COMPARISONS:
        a_ens, a_seeds = bundles[a]
        b_ens, b_seeds = bundles[b]
        report["comparisons"][f"{a} minus {b}"] = comparison(requested, a_ens, b_ens, a_seeds, b_seeds)
    baseline = unique(pd.DataFrame(json.loads(archive.read(BASELINE))), BASELINE)
    test = event[event.split.eq("test") & event.scored & np.isfinite(event.D)].set_index(KEY, drop=False)
    matched = test.loc[test.index.intersection(baseline.index)]
    test_pred = baseline.loc[matched.index]
    report["supplied_cf_stability"] = {
        "all_rows": len(baseline), "matched_development_keys": len(dev.index.intersection(baseline.index)),
        "required_test_keys": len(test), "matched_required_test_keys": len(matched),
        "test_extras": keys_as_records(baseline.index.difference(test.index)),
        "test_missing": keys_as_records(test.index.difference(baseline.index)),
        "test_pair_counts_by_run": matched.run_id.value_counts().sort_index().to_dict(),
        "test_failure_counts": failure_counts(test_pred),
        "test_rho": correlation(matched.D.to_numpy(), test_pred.D_hat.to_numpy()),
        "test_mae": float(np.abs(matched.D.to_numpy() - test_pred.D_hat.to_numpy()).mean()),
        "test_mean_speed_rmse": float(test_pred.speed_rmse.mean()),
        "test_mean_gap_rmse": float(test_pred.gap_rmse.mean()),
        "development_contrasts": "Unavailable for V-ft and U-roll. Zero development keys in the verified supplied baseline, which is distinct from cf-MLP-jac.",
    }
    for source in ("Src/phantomjam/stage4/folds.py", "Src/phantomjam/stage6/cv.py",
                   "Src/phantomjam/stage7/cv.py", "Src/phantomjam/stage11/sweep.py",
                   "Src/phantomjam/stage11/summarize.py", "Src/phantomjam/stage0/comparators.py",
                   "Src/phantomjam/stage0/subhi_data.py", "Src/phantomjam/splits.py",
                   "Results/stage7/summary.md", "Results/stage11/STAGE11_REPORT.md",
                   "Results/stage12/logs/stage12_driver.log"):
        archive.read(source)
    report["archive_member_sha256"] = dict(sorted(archive.sources.items()))
    args.output.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    archive.zip.close()


if __name__ == "__main__":
    main()
