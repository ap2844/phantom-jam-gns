"""Build the primary comparison table. Usage: py superiority_summary.py DL.zip out.json"""
import io
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

KEY = ["event_id", "pair_id"]
STAGES = {"V-ft": 6, "U-roll": 1, "U-ft": 7, "U-ft-x4": 7, "cf-V-ft": 11,
          "cf-MLP-jac": 5, "IDM-veh": 11, "IDM-type": 11}
COMPARISONS = [
    ("V-ft", "cf-stability"), ("U-roll", "cf-stability"), ("V-ft", "U-roll"),
    ("V-ft", "U-ft"), ("V-ft", "U-ft-x4"), ("V-ft", "cf-V-ft"),
    ("U-roll", "cf-MLP-jac"), ("V-ft", "IDM-veh"), ("U-roll", "IDM-type"),
]


def read_predictions(archive, name, cv, events, member="ensemble"):
    if name == "cf-stability":
        frame = pd.DataFrame(json.loads(archive.read("DL/work/Inputs/cf_baseline_predictions.json")))
        target = events[events.split.eq("test")]
    else:
        stage = {"U-roll": 4, "cf-MLP-jac": 11}.get(name, STAGES[name]) if cv else STAGES[name]
        path = f"DL/work/Results/stage{stage}/" + ("cv/" if cv else "")
        frame = pd.read_csv(io.BytesIO(archive.read(path + f"predictions/{name}_{member}.csv")))
        target = events[~events.split.eq("test")] if cv else events
    frame = frame.set_index(KEY, verify_integrity=True).sort_index()
    if not frame.index.equals(target.index):
        raise ValueError(f"Unmatched keys: {name}, cv={cv}")
    if "D" in frame:
        np.testing.assert_allclose(frame.D, target.D, atol=1e-9, equal_nan=True)
    return frame


def rho_gap(y, a, b):
    ranks = rankdata(np.stack((y, a, b)), axis=1)
    corr = np.corrcoef(ranks)
    return float(corr[0, 1] - corr[0, 2])


def paired(y, a, b, runs):
    names, index = np.unique(runs, return_inverse=True)
    estimate = rho_gap(y, a, b)
    reference = []
    for assignment in itertools.product((False, True), repeat=len(names)):
        swap = np.asarray(assignment)[index]
        reference.append(rho_gap(y, np.where(swap, b, a), np.where(swap, a, b)))
    count = sum(abs(v) >= abs(estimate) - 1e-12 for v in reference)
    return dict(delta=estimate, extreme=int(count), assignments=len(reference), p=count/len(reference))


def describe(y, a, b, runs):
    names, group = np.unique(runs, return_inverse=True)
    # Enumerate the multinomial support exactly. Rank ties induced by repeated
    # clusters are handled by reranking the expanded vectors at every draw.
    from math import factorial, prod
    effects, frequencies = [], []
    for draw in itertools.combinations_with_replacement(range(len(names)), len(names)):
        count = np.bincount(draw, minlength=len(names))
        freq = factorial(len(names)) // prod(factorial(int(n)) for n in count)
        idx = np.repeat(np.arange(len(group)), count[group])
        effects.append(rho_gap(y[idx], a[idx], b[idx]))
        frequencies.append(freq)
    # Inverse empirical CDF of the exact discrete four- or seven-run bootstrap.
    order = np.argsort(effects)
    mass = np.cumsum(np.asarray(frequencies)[order])
    return np.asarray(effects)[order][np.searchsorted(mass, np.array([.025, .975])*mass[-1])].tolist()


def main():
    result = {}
    with zipfile.ZipFile(sys.argv[1]) as archive:
        events = pd.read_parquet(io.BytesIO(archive.read("DL/work/Data/processed/astazero/events_v4.parquet")))
        events = events.set_index(KEY, verify_integrity=True).sort_index()
        for cv in (False, True):
            cohort = events[(events.split.eq("test") != cv) & events.scored & events.D.notna()]
            models = {}
            seeds = {}
            for name in [*STAGES] + ([] if cv else ["cf-stability"]):
                p = read_predictions(archive, name, cv, events).loc[cohort.index]
                if p.failed.isna().any() or p.failed.any() or not np.isfinite(p.D_hat).all():
                    raise ValueError(f"Failed scored prediction in {name}, cv={cv}")
                models[name] = p.D_hat.to_numpy()
                seeds[name] = []
                for i in range(5):
                    if name == "cf-stability" or name.startswith("IDM-"):
                        member = p
                    else:
                        member = read_predictions(archive, name, cv, events, f"seed{i}").loc[cohort.index]
                    if member.failed.isna().any() or member.failed.any() or not np.isfinite(member.D_hat).all():
                        raise ValueError(f"Failed scored prediction: {name}, seed {i}")
                    seeds[name].append(member.D_hat.to_numpy())
            comparisons = {}
            for left, right in COMPARISONS:
                if right not in models:
                    continue
                entry = {}
                for label, keep in (("pooled", np.ones(len(cohort), bool)),
                                    ("ACC-min", cohort.controller_type.eq("ACC-min").to_numpy())):
                    entry[label] = paired(cohort.D.to_numpy()[keep], models[left][keep],
                                          models[right][keep], cohort.run_id.to_numpy()[keep])
                y, a, b = cohort.D.to_numpy(), models[left], models[right]
                entry["run_resampling_95_percentile"] = describe(y, a, b, cohort.run_id.to_numpy())
                entry["mean_absolute_error_difference"] = float((abs(a-y)-abs(b-y)).mean())
                entry["seed_deltas"] = [rho_gap(y, x, z) for x, z in zip(seeds[left], seeds[right])]
                for column in ("controller_type", "run_id"):
                    entry[column] = {str(name): rho_gap(y[ix], a[ix], b[ix])
                                     for name, ix in cohort.groupby(column, observed=True).indices.items()}
                comparisons[f"{left} vs {right}"] = entry
            ordered = sorted((v["pooled"]["p"], k) for k, v in comparisons.items())
            adjusted = 0
            for i, (pvalue, k) in enumerate(ordered):
                adjusted = min(1, max(adjusted, (len(ordered)-i)*pvalue))
                comparisons[k]["pooled"]["holm_within_split"] = adjusted
            result["cv" if cv else "test"] = comparisons
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
