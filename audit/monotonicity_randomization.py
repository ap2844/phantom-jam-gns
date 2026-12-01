"""Run-level paired tests on the saved monotonicity comparison.

Usage: py monotonicity_randomization.py PATH_TO_EXTRACTED_DL [--question-a-p P]
Requires the accompanying monotonicity_audit.py, NumPy, pandas, SciPy and PyArrow.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from monotonicity_audit import KEY, MODELS, SEEDS, read_predictions, spearman, valid_rows


ENDPOINTS = ("rho_u_minus_m", "mae_u_minus_m")
TOLERANCE = 1e-12


def get_frame(stage, events, seed):
    m, u = (read_predictions(stage, events, model, seed) for model in MODELS)
    eligible = m.scored & m.split.eq("test")
    if not (valid_rows(m[eligible]) & valid_rows(u[eligible])).all():
        raise ValueError("An eligible historical test prediction failed")
    frame = m.loc[eligible, [*KEY, "run_id", "controller_type", "D"]].copy()
    frame["date"] = frame.run_id.str.split("_", n=1).str[0]
    frame["m"] = m.loc[eligible, "D_hat"]
    frame["u"] = u.loc[eligible, "D_hat"]
    frame["nonpositive_m"] = m.loc[eligible, "non_positive_gap"]
    frame["nonpositive_u"] = u.loc[eligible, "non_positive_gap"]
    return frame


def values(frame, swap=None):
    y, m, u = (frame[col].to_numpy() for col in ("D", "m", "u"))
    if swap is not None:
        m, u = np.where(swap, u, m), np.where(swap, m, u)
    rho_m, rho_u = spearman(y, m), spearman(y, u)
    mae_m, mae_u = np.abs(m - y).mean(), np.abs(u - y).mean()
    if rho_m is None or rho_u is None:
        raise ValueError("Undefined Spearman correlation in a label assignment")
    return {
        "rho_m": rho_m, "rho_u": rho_u, ENDPOINTS[0]: rho_u - rho_m,
        "mae_m": float(mae_m), "mae_u": float(mae_u), ENDPOINTS[1]: float(mae_u - mae_m),
    }


def swap_test(frame, cluster="run_id"):
    groups, names = pd.factorize(frame[cluster], sort=True)
    observed = values(frame)
    assignments = []
    for flags in product((False, True), repeat=len(names)):
        swapped = np.take(flags, groups)
        effects = values(frame, swapped)
        assignments.append({"swapped": [name for name, flag in zip(names, flags) if flag],
                            **{key: effects[key] for key in ENDPOINTS}})
    result = {"n_clusters": len(names), "n_label_assignments": len(assignments)}
    for key in ENDPOINTS:
        effects = np.array([row[key] for row in assignments])
        sign = 1 if key == ENDPOINTS[0] else -1
        count = int((np.abs(effects) >= abs(observed[key]) - TOLERANCE).sum())
        direction = int((sign * effects >= sign * observed[key] - TOLERANCE).sum())
        result[key] = {
            "observed": observed[key],
            "two_sided_extreme_assignments": count,
            "two_sided_p": count / len(assignments),
            "directional_extreme_assignments": direction,
            "directional_p_reference": direction / len(assignments),
        }
    return {**result, "assignments": assignments}


def run_bootstrap(frame):
    groups = [g.index.to_numpy() for _, g in frame.groupby("run_id")]
    draws = []
    for draw in product(range(len(groups)), repeat=len(groups)):
        sample = frame.loc[np.concatenate([groups[g] for g in draw])]
        draws.append(values(sample))
    return {
        "exact_ordered_resamples": len(draws),
        "descriptive_percentiles_025_975": {
            key: np.quantile([d[key] for d in draws], [0.025, 0.975]).tolist()
            for key in ENDPOINTS
        },
    }


def holm_pair(a_p, b_p):
    p = sorted(((a_p, "A"), (b_p, "B")))
    low_adj = min(1, 2 * p[0][0])
    return {p[0][1]: low_adj, p[1][1]: max(low_adj, p[1][0])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dl_directory", type=Path)
    ap.add_argument("--question-a-p", type=float)
    args = ap.parse_args()
    if args.question_a_p is not None and not 0 <= args.question_a_p <= 1:
        ap.error("--question-a-p must lie in [0, 1]")
    work = args.dl_directory / "work"
    events = pd.read_parquet(work / "Data/processed/astazero/events_v4.parquet")
    stage = work / "Results/stage1"
    frame = get_frame(stage, events, "ensemble")
    run_test = swap_test(frame)
    seed_results = {}
    for seed in SEEDS:
        seeded = get_frame(stage, events, seed)
        test = swap_test(seeded)
        seed_results[seed] = {key: test[key] for key in ENDPOINTS}
    by_run = {
        run: {"n_pairs": len(g), "n_events": int(g.event_id.nunique()),
              "controller": g.controller_type.unique().tolist(), **values(g)}
        for run, g in frame.groupby("run_id")
    }
    acc_min = frame[frame.controller_type.eq("ACC-min")]
    feasible = frame[~(frame.nonpositive_m | frame.nonpositive_u)]
    result = {
        "n_pairs": len(frame),
        "n_events": int(frame.event_id.nunique()),
        "failed_eligible": 0,
        "nonpositive_gap_unique_pairs": {
            "M-roll": int(frame.nonpositive_m.sum()), "U-roll": int(frame.nonpositive_u.sum()),
        },
        "observed": values(frame),
        "whole_run_exact_test": run_test,
        "whole_run_bootstrap_sensitivity": run_bootstrap(frame),
        "whole_day_swap_sensitivity": swap_test(frame, "date"),
        "by_run": by_run,
        "per_seed_exploratory_whole_run_tests": seed_results,
        "acc_min_exploratory": {"n_pairs": len(acc_min), **swap_test(acc_min)},
        "common_feasible_exploratory": {"n_pairs": len(feasible), **swap_test(feasible)},
    }
    if args.question_a_p is not None:
        b_p = run_test[ENDPOINTS[0]]["two_sided_p"]
        result["two_primary_tests_holm"] = {
            "raw": {"A": args.question_a_p, "B": b_p},
            "adjusted": holm_pair(args.question_a_p, b_p),
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
