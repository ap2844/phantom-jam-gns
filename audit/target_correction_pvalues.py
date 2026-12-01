"""Two-sided run swap and descriptive resampling checks for Stage 10 target correction.

Run with numpy, pandas, and pyarrow installed:
    python target_correction_pvalues.py DL.zip --output target_correction_pvalues.json
"""
import argparse
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = "DL/work/"
SOURCE = "Results/stage10/I5/predictions/"
KEY = ["event_id", "pair_id"]
TOL = 1e-12


def archive_csv(archive, path):
    return pd.read_csv(io.BytesIO(archive.read(ROOT + SOURCE + path)))


def predicted_pairs(archive, eligible, suffix, member):
    merged = eligible.copy()
    for arm in ("corr", "plain"):
        path = f"N-{arm}{suffix}_{member}.csv"
        prediction = archive_csv(archive, path)
        columns = KEY + ["D_hat", "failed", "non_positive_gap"]
        merged = merged.merge(prediction[columns], how="left", on=KEY, validate="one_to_one")
        merged = merged.rename(columns={key: f"{key}_{arm}" for key in columns[2:]})
    valid = np.all(np.isfinite(merged[["D_hat_corr", "D_hat_plain"]]), axis=1)
    valid &= merged.failed_corr.eq(False) & merged.failed_plain.eq(False)
    if valid.sum() != len(eligible):
        raise ValueError("Run-swap analysis requires finite, unfailed forecasts in both arms.")
    return merged.assign(delta=merged.D_hat_corr - merged.D_hat_plain)


def grouped_means(frame, cluster):
    return frame.groupby(cluster, sort=True).agg(
        units=("delta", "size"), events=("event_id", "nunique"), days=("date", "nunique"),
        difference=("delta", "mean")).reset_index()


def exact_swap(difference, weights):
    weights = np.asarray(weights, dtype=float)
    scores = difference * weights / weights.sum()
    observed = scores.sum()
    signs = np.array(list(itertools.product((-1, 1), repeat=len(scores))), dtype=int)
    null = signs @ scores
    two_sided = int((np.abs(null) >= abs(observed) - TOL).sum())
    return {
        "observed": float(observed), "n_units": len(scores), "null_draws": len(null),
        "as_or_more_extreme": two_sided, "two_sided_p": two_sided / len(null),
        "smallest_possible_two_sided_p": 2 / len(null),
    }


def exact_resample(difference, weights):
    weights = np.asarray(weights, dtype=float)
    observed = np.average(difference, weights=weights)
    n = len(difference)
    # Enumeration weights ordered tuples equally, including repeated clusters.
    draw = np.array(list(itertools.product(range(n), repeat=n)))
    resampled_weights = weights[draw]
    bootstrap = (difference[draw] * resampled_weights).sum(1) / resampled_weights.sum(1)
    centered = bootstrap - observed
    extremes = int((np.abs(centered) >= abs(observed) - TOL).sum())
    return {
        "ordered_draws": len(draw),
        "percentile_95_range": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        "centered_tail_count": extremes,
        "null_centered_empirical_tail_fraction": extremes / len(draw),
        "centered_support": [float(centered.min()), float(centered.max())],
    }


def leave_one_out(difference, weights):
    result = []
    for i in range(len(weights)):
        keep = np.arange(len(weights)) != i
        result.append(float(np.average(difference[keep], weights=weights[keep])))
    return result


def checkpoint_record(archive, eligible, suffix):
    ensemble = predicted_pairs(archive, eligible, suffix, "ensemble")
    run = grouped_means(ensemble, "run_id")
    day = grouped_means(ensemble, "date")
    weights = run.units.to_numpy()
    difference = run.difference.to_numpy()
    seed_results = []
    reference_order = run.run_id.tolist()
    for seed in range(5):
        frame = predicted_pairs(archive, eligible, suffix, f"seed{seed}")
        grouped = grouped_means(frame, "run_id").set_index("run_id").loc[reference_order]
        seed_results.append({
            "seed": seed, "pooled_pair_weighted_effect": float(frame.delta.mean()),
            "n_runs_strictly_negative": int((grouped.difference < 0).sum()),
            "effect_by_run": grouped.difference.tolist(),
        })
    contact_free = ~ensemble.non_positive_gap_corr & ~ensemble.non_positive_gap_plain
    return {
        "eligible": len(eligible), "common_valid": len(ensemble),
        "common_valid_contact_free": int(contact_free.sum()),
        "contact_free_effect": float(ensemble.loc[contact_free, "delta"].mean()),
        "n_events": int(ensemble.event_id.nunique()), "n_runs": len(run), "n_days": len(day),
        "runs": run.to_dict("records"), "seeds": seed_results,
        "paired_pair_weighted_run_swap": exact_swap(difference, weights),
        "paired_equal_run_weight_swap": exact_swap(difference, np.ones_like(weights)),
        "paired_day_swap_sensitivity": exact_swap(day.difference.to_numpy(), day.units.to_numpy()),
        "pair_weighted_run_resampling_sensitivity": exact_resample(difference, weights),
        "equal_run_weight_resampling_sensitivity": exact_resample(difference, np.ones_like(weights)),
        "pair_weighted_leave_one_run_out": dict(zip(
            reference_order, leave_one_out(difference, weights))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        raw = archive.read(ROOT + "Data/processed/astazero/events_v4.parquet")
        events = pd.read_parquet(io.BytesIO(raw))
        eligible = events.loc[events.scored & np.isfinite(events.D) & events.split.eq("test"),
                              KEY + ["run_id", "date", "D"]]
        if len(eligible) != 84 or eligible.run_id.nunique() != 4:
            raise ValueError("Unexpected historical test population.")
        report = {
            "selected": checkpoint_record(archive, eligible, ""),
            "epoch_100": checkpoint_record(archive, eligible, "@final"),
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
