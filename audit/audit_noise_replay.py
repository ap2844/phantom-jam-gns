"""Recompute noise-audit endpoints from the supplied DL.zip without training.

Requires numpy, pandas, scipy, and pyarrow.
Run: python audit_noise_replay.py PATH_TO_DL.zip --output audit_noise_replay.json
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = "DL/work/"
STAGE = "Results/stage10/"
KEY = ["event_id", "pair_id"]
ARMS = ("N-clean", "N-plain", "N-corr", "N-sham", "N-part50")
GROW = 1.05
STABLE_REPLAY = 1.0


def archive_csv(archive, name):
    return pd.read_csv(io.BytesIO(archive.read(ROOT + name)))


def finite_float(value):
    return float(value) if np.isfinite(value) else None


def spearman(x, y):
    x, y = rankdata(x), rankdata(y)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def metrics(observed, predicted):
    error = predicted - observed
    grow = observed > GROW
    return np.array([
        spearman(observed, predicted),
        error.mean(),
        np.abs(error).mean(),
        error[grow].mean() if grow.any() else np.nan,
        (predicted[grow] < STABLE_REPLAY).mean() if grow.any() else np.nan,
    ])


METRICS = ("spearman", "signed_bias_all", "mae_all", "signed_bias_growing", "fsr_growing")


def paired_resamples(frame, left, right, cluster, n_boot):
    observed = frame.D.to_numpy(float)
    first = frame[left].to_numpy(float)
    second = frame[right].to_numpy(float)
    groups = list(frame.groupby(cluster, sort=True).indices.values())
    n_groups = len(groups)
    rng = np.random.default_rng(20261201)
    indices = rng.integers(0, n_groups, size=(n_boot, n_groups))

    def delta(ix):
        return metrics(observed[ix], first[ix]) - metrics(observed[ix], second[ix])

    estimate = delta(np.arange(len(frame)))
    boot = np.array([delta(np.concatenate([groups[g] for g in draw])) for draw in indices])
    loo = np.array([delta(np.concatenate([g for j, g in enumerate(groups) if j != i]))
                    for i in range(n_groups)])
    result = {}
    for i, name in enumerate(METRICS):
        column = boot[:, i]
        valid = np.isfinite(column)
        result[name] = {
            "estimate": finite_float(estimate[i]),
            "percentile_95pct": [finite_float(x) for x in np.nanpercentile(column, [2.5, 97.5])],
            "bootstrap_defined": int(valid.sum()),
            "leave_one_cluster_out_range": [finite_float(np.nanmin(loo[:, i])),
                                             finite_float(np.nanmax(loo[:, i]))],
        }
    return result


def score_one(frame):
    valid = ~frame.failed & np.isfinite(frame.D_hat)
    usable = frame[valid]
    growing = frame.D > GROW
    growing_used = usable.D > GROW
    return {
        "eligible": len(frame), "valid": int(valid.sum()), "analyzed": len(usable),
        "failed": int((~valid).sum()), "nonfinite_dhat": int((~np.isfinite(frame.D_hat)).sum()),
        "still_falling": int(frame.still_falling.sum()), "non_positive_gap": int(frame.non_positive_gap.sum()),
        "failure_reasons": frame.loc[~valid, "failure_reason"].fillna("unrecorded").value_counts().to_dict(),
        "growing_eligible": int(growing.sum()), "growing_analyzed": int(growing_used.sum()),
        "growing_false_stable": int((growing_used & (usable.D_hat < STABLE_REPLAY)).sum()),
        "growing_replay_ties": int((growing_used & (usable.D_hat == STABLE_REPLAY)).sum()),
        "mean_speed_rmse": finite_float(usable.speed_rmse.mean()),
        "mean_gap_rmse": finite_float(usable.gap_rmse.mean()),
        **{k: finite_float(v) for k, v in zip(METRICS, metrics(usable.D.values, usable.D_hat.values))},
    }


def outcomes(archive, population, n_boot):
    source = {}
    report = {}
    for checkpoint, suffix in (("selected", ""), ("final", "@final")):
        predictions = {}
        for arm in ARMS:
            predictions[arm] = {}
            for member in ("ensemble", *[f"seed{x}" for x in range(5)]):
                name = f"{STAGE}I5/predictions/{arm}{suffix}_{member}.csv"
                source[name] = hashlib.sha256(archive.read(ROOT + name)).hexdigest()
                predictions[arm][member] = population.merge(
                    archive_csv(archive, name), on=KEY, how="left", validate="one_to_one")
                if predictions[arm][member].failed.isna().any():
                    raise ValueError(f"Missing prediction key in {name}")
        report[checkpoint] = {}
        for split, split_rows in (("test", population.split == "test"), ("development", population.split != "test")):
            scores = {}
            for arm in ARMS:
                per_member = {}
                for member, frame in predictions[arm].items():
                    fold = frame[split_rows]
                    per_member[member] = {
                        "pooled": score_one(fold),
                        "ACC-min": score_one(fold[fold.controller_type == "ACC-min"]),
                    }
                scores[arm] = per_member
            paired = {}
            # The same-draw plain arm is the primary contrast. Sham checks coupling.
            for left, right in (("N-corr", "N-plain"), ("N-corr", "N-sham")):
                joint = population[split_rows].copy()
                for arm in (left, right):
                    model = predictions[arm]["ensemble"][split_rows]
                    joint[arm] = model.D_hat
                    joint[arm + "_ok"] = ~model.failed & np.isfinite(model.D_hat)
                    joint[arm + "_no_contact"] = ~model.non_positive_gap
                joint = joint[joint[left + "_ok"] & joint[right + "_ok"]]
                result = {}
                result["common_valid"] = len(joint)
                result["common_valid_collision_free"] = int(
                    (joint[left + "_no_contact"] & joint[right + "_no_contact"]).sum())
                point_no_contact = joint[joint[left + "_no_contact"] & joint[right + "_no_contact"]]
                a, b = (metrics(point_no_contact.D.values, point_no_contact[arm].values)
                        for arm in (left, right))
                result["collision_free_sensitivity_delta"] = {
                    k: finite_float(v) for k, v in zip(METRICS, a - b)}
                for cluster in ("run_id", "event_id"):
                    result[cluster] = paired_resamples(joint, left, right, cluster, n_boot)
                paired[f"{left} minus {right}"] = result
            report[checkpoint][split] = {"scores": scores, "paired": paired}
    return report, source


def margin_scores(frame):
    ok = frame[np.isfinite(frame.margin)].copy()
    # Linearize the reported semi-implicit follower update at positive v.
    # Use the same velocity-position relation for a hypothetical lead input.
    # With A=dt^2 f_s, B=dt(f_dv-f_v), C=dt f_dv, the transfer gain condition
    # is sign of |den|^2-|num|^2 = 2*w*(q + 2*(1-B)*w), w=1-cos(omega).
    dt = 0.1
    a = dt**2 * ok.f_s
    b = dt * (ok.f_dv - ok.f_v)
    c = dt * ok.f_dv
    local = (a > 0) & (b > 0) & (4 - 2*b - a > 0)
    q = a * (b - c - 2) + b*b - c*c
    continuous_local = (ok.f_s > 0) & (ok.f_dv - ok.f_v > 0)
    ok = ok.assign(
        fv_term=0.5 * ok.f_v**2,
        mixed_term=-ok.f_dv * ok.f_v,
        gap_term=-ok.f_s,
        nonnegative_margin=ok.margin >= 0,
        continuous_local=continuous_local,
        continuous_string=continuous_local & (ok.margin >= 0),
        discrete_local=local,
        discrete_string=local & (q >= 0) & (q + 4*(1-b) >= 0),
    )
    return {
        "n_bins": len(frame), "n_equilibria": len(ok),
        **{k: finite_float(ok[k].mean()) for k in (
            "f_s", "f_dv", "f_v", "margin", "fv_term", "mixed_term", "gap_term",
            "nonnegative_margin", "continuous_local", "continuous_string",
            "discrete_local", "discrete_string")},
        "median_margin": finite_float(ok.margin.median()),
    }


def margins(archive):
    table = archive_csv(archive, STAGE + "I5/margins.csv")
    output = {}
    keys = ["controller", "seed", "bin"]
    for ck, group in table.groupby("ckpt"):
        output[ck] = {}
        for arm, frame in group.groupby("model"):
            output[ck][arm] = {"overall": margin_scores(frame)}
            for controller, ct in frame.groupby("controller"):
                output[ck][arm][controller] = margin_scores(ct)
        for control in ("N-plain", "N-sham"):
            left = group[group.model == "N-corr"]
            right = group[group.model == control]
            matched = left.merge(right, on=keys, suffixes=("_corrected", "_control"), validate="one_to_one")
            keep = np.isfinite(matched.margin_corrected) & np.isfinite(matched.margin_control)
            both = matched[keep]
            corrected = left.merge(both[keys], on=keys, validate="one_to_one")
            other = right.merge(both[keys], on=keys, validate="one_to_one")
            output[ck][f"paired with {control}"] = {
                "corrected": margin_scores(corrected), "control": margin_scores(other)}
    return output


def historical(archive):
    name = ROOT + "Results/learned/fixed_budget/runs.json"
    rows = json.loads(archive.read(name))
    out = {}
    modes_and_doses = (("zero", 0), ("plain", 5), ("plain", 10),
                       ("corrected", 3.5), ("corrected", 5), ("corrected", 7), ("partial", 5))
    fields = ("n_failed", "n_growing_acc_min", "n_predictions", "false_stability_rate",
              "signed_amplification_bias", "amplification_mae", "n_collisions", "speed_rmse", "gap_rmse")
    for mode, dose in modes_and_doses:
        group = [row for row in rows if row["mode"] == mode and row["eta_percent"] == dose]
        if len(group) != 5 or not all(r["budget_compliant"] for r in group):
            raise ValueError("Historical aggregation lacks compliant seeds")
        out[f"{mode}_{dose:g}"] = {
            ck: {k: {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}
                 for k in fields if (values := [r[k] for r in checkpoint_rows])}
            for ck, checkpoint_rows in (("selected", group), ("final", [r["final_epoch_sensitivity"] for r in group]))
        }
    return out


def optimization(archive):
    output = {}
    for arm in ARMS:
        rows = []
        for controller in ("human", "ACC-min", "ACC-max"):
            for seed in range(5):
                folder = f"{STAGE}runs/{arm}/{controller}_seed{seed}/"
                manifest = json.loads(archive.read(ROOT + folder + "manifest.json"))
                hist = archive_csv(archive, folder + "history.csv")
                rows.append({
                    "controller": controller, "seed": seed, "epochs": int(hist.shape[0]),
                    "selected_epoch": int(hist.loc[hist.val_total.idxmin(), "epoch"]),
                    "selected_clean_val_total": float(hist.val_total.min()),
                    "final_clean_val_total": float(hist.val_total.iloc[-1]),
                    "manifest": manifest,
                })
        output[arm] = rows
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=4999)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        raw = archive.read(ROOT + "Data/processed/astazero/events_v4.parquet")
        events = pd.read_parquet(io.BytesIO(raw))
        population = events[events.scored.astype(bool) & np.isfinite(events.D)].reset_index(drop=True)
        analyzed, hashes = outcomes(archive, population, args.bootstrap_draws)
        report = {
            "bootstrap_draws": args.bootstrap_draws,
            "event_parquet_sha256": hashlib.sha256(raw).hexdigest(),
            "prediction_sha256": hashes,
            "counts": events.groupby(["split", "scored"], dropna=False).size().rename("pairs").reset_index().to_dict("records"),
            "population_by_run": population.groupby(["split", "run_id"]).agg(
                pairs=("D", "size"), events=("event_id", "nunique")).reset_index().to_dict("records"),
            "observed_growing_by_split_and_controller": population[population.D > GROW].groupby(
                ["split", "controller_type"]).size().rename("pairs").reset_index().to_dict("records"),
            "stage10_replay": analyzed,
            "stage10_margins": margins(archive),
            "historical_pass2": historical(archive),
            "stage10_optimization": optimization(archive),
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
