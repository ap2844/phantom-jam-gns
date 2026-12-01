"""Read saved models and predictions without fitting. Usage: py monotonicity_audit.py PATH_TO_DL

Requires numpy, pandas, scipy and pyarrow. PATH_TO_DL is the DL directory extracted
from DL.zip. Prints the evidence record as JSON. Spearman ties use average ranks.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata


KEY = ["event_id", "pair_id"]
INPUTS = ["gap", "dv", "v"]
MODELS = ("M-roll", "U-roll")
ARMS = (*MODELS, "M-roll-200", "U-acc")
SEEDS = tuple(f"seed{s}" for s in range(5))


def read_predictions(stage, events, model, seed):
    file = stage / "predictions" / f"{model}_{seed}.csv"
    rows = pd.read_csv(file)
    fields = ["D", "scored", "split", "controller_type"]
    joined = events.merge(rows, on=KEY, how="outer", suffixes=("", "_saved"),
                          indicator=True, validate="one_to_one")
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Prediction key mismatch: {file}")
    for field in fields:
        a, b = joined[field], joined[f"{field}_saved"]
        agree = (a.eq(b) | (a.isna() & b.isna())).all()
        if field == "D":
            agree = np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)
        if not agree:
            raise ValueError(f"Prediction metadata mismatch: {file}, {field}")
    return joined.drop(columns=["_merge", *(f"{field}_saved" for field in fields)])


def spearman(y, p):
    ranks = rankdata(np.column_stack((y, p)), axis=0)
    if len(ranks) < 2 or np.any(ranks.std(axis=0) == 0):
        return None
    return float(np.corrcoef(ranks.T)[0, 1])


def scores(frame, predictions):
    y = frame.D.to_numpy()
    p = frame[predictions].to_numpy()
    return {
        "rho": spearman(y, p),
        "mae": float(np.abs(p - y).mean()),
        "signed_error": float((p - y).mean()),
    }


def valid_rows(frame):
    return frame.scored & np.isfinite(frame.D) & np.isfinite(frame.D_hat) & ~frame.failed


def count_and_score(frame):
    valid = valid_rows(frame)
    counts = {
        "labeled": int(frame.scored.sum()),
        "ineligible_from_event_labels": int((~frame.scored).sum()),
        "failed_eligible": int((frame.scored & ~valid).sum()),
        "valid": int(valid.sum()),
        "nonpositive_eligible": int((frame.scored & frame.non_positive_gap).sum()),
    }
    if counts["failed_eligible"]:
        raise ValueError(f"Strict score is undefined because required predictions failed: {counts}")
    return {
        **counts,
        "speed_rmse_mean_of_pairs": float(frame.loc[valid, "speed_rmse"].mean()),
        "gap_rmse_mean_of_pairs": float(frame.loc[valid, "gap_rmse"].mean()),
        **scores(frame[valid], "D_hat"),
    }


def contrast(frame):
    constrained = scores(frame, "M-roll")
    unconstrained = scores(frame, "U-roll")
    return {key: unconstrained[key] - value
            for key, value in constrained.items()
            if value is not None and unconstrained[key] is not None}


def summarize_pairs(frame, n_boot=5000):
    run_groups = {run: group.index.to_numpy() for run, group in frame.groupby("run_id")}
    event_groups = [group.index.to_numpy() for _, group in frame.groupby("event_id")]
    base = contrast(frame)
    rng = np.random.default_rng(81467)
    draws = rng.integers(0, len(event_groups), size=(n_boot, len(event_groups)))
    estimate = []
    for draw in draws:
        estimate.append(contrast(frame.loc[np.concatenate([event_groups[i] for i in draw])]))
    finite_ci = {}
    for key in base:
        values = [b[key] for b in estimate if key in b]
        finite_ci[key] = {
            "percentiles_025_975": np.quantile(values, [0.025, 0.975]).tolist(),
            "draws": len(values),
        }
    run_names = list(run_groups)
    whole_run_draws = []
    if len(run_names) == 4:
        for draw in product(run_names, repeat=4):
            sample = frame.loc[np.concatenate([run_groups[r] for r in draw])]
            whole_run_draws.append(contrast(sample))
    return {
        "n_pairs": len(frame),
        "n_events": len(event_groups),
        "n_runs": len(run_groups),
        "n_follower_vehicles": int(frame.follower_vehicle.nunique()),
        "U_minus_M": base,
        "event_bootstrap_descriptive": finite_ci,
        "four_run_exact_resampling_descriptive": {
            key: {
                "percentiles_025_975": np.quantile(
                    [b[key] for b in whole_run_draws if key in b], [0.025, 0.975]).tolist(),
                "draws": sum(key in b for b in whole_run_draws),
            } for key in base
        } if whole_run_draws else None,
        "by_run": {r: {"pairs": len(ix), **contrast(frame.loc[ix])}
                   for r, ix in run_groups.items()},
        "omit_one_run": {r: contrast(frame.drop(index=ix)) for r, ix in run_groups.items()},
    }


def jacobian(checkpoint, x):
    with np.load(checkpoint) as a:
        weights = [a[f"W{i}"].astype(float) for i in (1, 2, 3)]
        if str(a["variant"]) == "monotone":
            weights = [np.logaddexp(0, w) for w in weights]
        w1, w2, w3 = weights
        scale = np.array([1, 1, -1]) / a["input_std"]
        z = (x - a["input_mean"]) * scale
        h1 = np.tanh(z @ w1.T + a["b1"])
        h2 = np.tanh(h1 @ w2.T + a["b2"])
        return (((1 - h2**2) * w3) @ w2 * (1 - h1**2)) @ w1 * scale


def supported_derivatives(base, stage, pairs, events):
    """ACC-min test states in actual scored-pair windows, sampled at ~1 Hz."""
    c = "ACC-min"
    with (base / "Configs/splits/by_run_time_blocks.toml").open("rb") as f:
        split = tomllib.load(f)
    p = pairs[pairs.controller_type.eq(c)].copy()
    tr = p[~p.run_id.isin(split["test"] + split["val"] + split["time_blocks"]["runs"])]
    events = events[events.split.eq("test") & events.controller_type.eq(c) & events.scored]
    runs = {name: rows for name, rows in tr.groupby("run_id")}
    with np.load(stage / f"runs/M-roll/{c}_seed0/params.npz") as a:
        mean, scale = a["input_mean"], a["input_std"]
    np.testing.assert_allclose(tr[INPUTS].mean(), mean, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(tr[INPUTS].std(ddof=0), scale, rtol=1e-6)
    training_cloud = {
        r: (pd.concat([vehicle.sort_values("t").iloc[::10]
                       for _, vehicle in rows.groupby("position")])[INPUTS].to_numpy() - mean) / scale
        for r, rows in runs.items()
    }
    # Calibrate support with cross-run distances so adjacent observations in the
    # same training trajectory cannot determine their own neighborhood cutoff.
    calibrating = []
    for name, cloud in training_cloud.items():
        reference = np.concatenate([x for r, x in training_cloud.items() if r != name])
        calibrating.extend(cKDTree(reference).query(cloud, k=20)[0][:, -1])
    support_cut = float(np.quantile(calibrating, 0.95))
    samples = []
    for event in events.itertuples(index=False):
        window = p[p.run_id.eq(event.run_id) & p.position.eq(event.position)
                   & p.t.between(event.window_start - 1e-5, event.foll_search_end + 1e-5)]
        samples.append(window.sort_values("t").iloc[::10].assign(event_id=event.event_id,
                                                                 pair_id=event.pair_id))
    sample = pd.concat(samples, ignore_index=True)
    tree = cKDTree(np.concatenate(list(training_cloud.values())))
    d = tree.query((sample[INPUTS].to_numpy() - mean) / scale, k=20)[0][:, -1]
    supported = sample[d <= support_cut].copy()
    result = {
        "cutoff_20th_neighbor_in_normalized_space": support_cut,
        "test_states": len(sample),
        "supported_states": len(supported),
        "supported_test_pairs": len(supported[KEY].drop_duplicates()),
        "support_by_run": {r: {"total": len(rows), "supported": int(rows.index.isin(supported.index).sum())}
                           for r, rows in sample.groupby("run_id")},
    }
    jcols = ["f_s", "f_dv", "f_v"]
    sign = np.array([1, 1, -1])
    for model in MODELS:
        summaries = []
        for seed in range(5):
            checkpoint = stage / f"runs/{model}/{c}_seed{seed}/params.npz"
            with np.load(checkpoint) as a:
                np.testing.assert_array_equal(a["input_mean"], mean)
                np.testing.assert_array_equal(a["input_std"], scale)
            jac = jacobian(checkpoint, supported[INPUTS].to_numpy())
            signed = jac * sign
            negative = supported[KEY].assign(**dict(zip(jcols, (signed < -1e-10).T)))
            consequential = supported[KEY].assign(**dict(zip(jcols, (signed * scale < -0.05).T)))
            summaries.append({
                "seed": seed,
                "physical_derivatives_p05_p50_p95": dict(zip(
                    jcols, np.quantile(jac, [0.05, 0.50, 0.95], axis=0).T.tolist())),
                "pair_balanced_violation_share": negative.groupby(KEY)[jcols].mean().mean().to_dict(),
                "pair_balanced_share_implying_more_than_0.05_mps2_per_sd_locally": (
                    consequential.groupby(KEY)[jcols].mean().mean().to_dict()),
            })
        result[model] = summaries
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dl_directory", type=Path)
    base = cli.parse_args().dl_directory / "work"
    stage = base / "Results/stage1"
    data = base / "Data/processed/astazero"
    pair_file = data / "pairs.parquet"
    events = pd.read_parquet(data / "events_v4.parquet")
    pairs = pd.read_parquet(pair_file)
    with pair_file.open("rb") as f:
        data_sha = hashlib.file_digest(f, "sha256").hexdigest()
    models = {(m, s): read_predictions(stage, events, m, s)
              for m in ARMS for s in ("ensemble", *SEEDS)}
    metrics = {}
    matched = {}
    for split in ("dev", "test"):
        metrics[split] = {}
        matched[split] = {}
        for subgroup in ("overall", "ACC-min"):
            metrics[split][subgroup] = {}
            for model in ARMS:
                metrics[split][subgroup][model] = {}
                for seed in ("ensemble", *SEEDS):
                    df = models[(model, seed)]
                    df = df[df.split.isin(["train", "val"] if split == "dev" else ["test"])]
                    if subgroup != "overall":
                        df = df[df.controller_type.eq(subgroup)]
                    metrics[split][subgroup][model][seed] = count_and_score(df)
            matched[split][subgroup] = {}
            for seed in ("ensemble", *SEEDS):
                m, u = (models[(m, seed)] for m in MODELS)
                keep = valid_rows(m) & valid_rows(u)
                keep &= m.split.isin(["train", "val"] if split == "dev" else ["test"])
                if subgroup != "overall":
                    keep &= m.controller_type.eq(subgroup)
                frame = m.loc[keep, [*KEY, "run_id", "follower_vehicle", "D"]]
                frame = frame.assign(**{"M-roll": m.loc[keep, "D_hat"], "U-roll": u.loc[keep, "D_hat"]})
                matched[split][subgroup][seed] = (
                    summarize_pairs(frame) if seed == "ensemble" else contrast(frame))
                if seed == "ensemble":
                    feasible = frame[~m.loc[keep, "non_positive_gap"] & ~u.loc[keep, "non_positive_gap"]]
                    matched[split][subgroup][seed]["common_feasible_sensitivity"] = {
                        "n_pairs": len(feasible), **contrast(feasible),
                    }
    manifests = []
    for model in ARMS:
        for file in sorted((stage / "runs" / model).glob("*/manifest.json")):
            m = json.loads(file.read_text())
            if m["pairs_parquet_sha256"] != data_sha:
                raise ValueError(f"Saved data checksum differs for {file}")
            manifests.append({key: m[key] for key in ("config_id", "controller", "seed",
                                                     "n_params", "epochs_run", "best_epoch",
                                                     "best_val_loss", "code_sha256")})
    result = {
        "pairs_parquet_sha256": data_sha,
        "events_parquet_sha256": hashlib.sha256((data / "events_v4.parquet").read_bytes()).hexdigest(),
        "metrics": metrics,
        "paired": matched,
        "derivatives": supported_derivatives(base, stage, pairs, events),
        "run_manifest_fields": manifests,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
