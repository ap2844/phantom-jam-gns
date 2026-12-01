"""Exact whole-run label-swap checks for the archived Stage 10 and Stage 1 predictions.

The script deliberately treats a test run as the smallest candidate independent
unit. It does not use rows, events, or fitted seeds as independent replicates.
Run with the extracted DL directory, for example:
    py paired_cluster_tests.py work/constraint/DL --output paired_cluster_tests.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rho(y, x):
    return float(np.corrcoef(rankdata(y), rankdata(x))[0, 1])


def p_exact(null, observed):
    """Two-sided exact p under the explicitly enumerated label-swap null."""
    return float(np.mean(np.abs(null) >= abs(observed) - 1e-12))


def cluster_swap(frame, left, right, stat):
    """Swap two model columns as a block within each run, then recompute stat."""
    runs = sorted(frame.run_id.unique())
    observed = stat(frame, left, right)
    null = []
    for signs in itertools.product((0, 1), repeat=len(runs)):
        swapped = frame.copy()
        for run, flag in zip(runs, signs):
            if flag:
                rows = swapped.run_id.eq(run)
                a = swapped.loc[rows, left].copy()
                swapped.loc[rows, left] = swapped.loc[rows, right]
                swapped.loc[rows, right] = a
        null.append(stat(swapped, left, right))
    by_run = {
        run: stat(frame.loc[frame.run_id.eq(run)], left, right)
        for run in runs
    }
    return {
        "n_runs": len(runs),
        "runs": runs,
        "estimate": observed,
        "by_run": by_run,
        "all_run_directions_agree": bool(all(np.sign(v) == np.sign(observed) for v in by_run.values())),
        "null_distribution": null,
        "exact_two_sided_p": p_exact(null, observed),
        "exact_one_sided_p_in_observed_direction": float(np.mean(
            np.asarray(null) <= observed + 1e-12 if observed < 0 else np.asarray(null) >= observed - 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dl", type=Path)
    parser.add_argument("--output", type=Path, default=Path("paired_cluster_tests.json"))
    args = parser.parse_args()
    root = args.dl / "work"
    events = pd.read_parquet(root / "Data/processed/astazero/events_v4.parquet")
    test = events.loc[events.split.eq("test")].copy()
    key = ["event_id", "pair_id"]

    # A: target correction versus same-input plain, five-seed ensemble.
    pred_dir = root / "Results/stage10/I5/predictions"
    report = {"target_correction": {}, "hard_monotonicity": {}}
    for suffix, label in (("", "selected"), ("@final", "final")):
        current = test[[*key, "run_id", "D"]].copy()
        for model in ("N-corr", "N-plain"):
            p = pd.read_csv(pred_dir / f"{model}{suffix}_ensemble.csv")
            current = current.merge(p[[*key, "D_hat"]].rename(columns={"D_hat": model}), on=key,
                                    validate="one_to_one")
        current = current.replace([np.inf, -np.inf], np.nan).dropna()
        def signed_mean(f, a, b):
            # observed D cancels in a paired signed-error contrast.
            return float((f[a] - f[b]).mean())
        def mae_delta(f, a, b):
            return float((np.abs(f[a] - f.D) - np.abs(f[b] - f.D)).mean())
        seed_summary = []
        for seed in range(5):
            seeded = test[[*key, "run_id", "D"]].copy()
            for model in ("N-corr", "N-plain"):
                p = pd.read_csv(pred_dir / f"{model}{suffix}_seed{seed}.csv")
                seeded = seeded.merge(p[[*key, "D_hat"]].rename(columns={"D_hat": model}), on=key,
                                      validate="one_to_one")
            seeded = seeded.replace([np.inf, -np.inf], np.nan).dropna()
            seed_summary.append({"seed": seed,
                "signed_prediction_shift_corr_minus_plain": signed_mean(seeded, "N-corr", "N-plain"),
                "mae_change_corr_minus_plain": mae_delta(seeded, "N-corr", "N-plain")})
        report["target_correction"][label] = {
            "n_pairs": len(current), "n_events": int(current.event_id.nunique()),
            "signed_prediction_shift_corr_minus_plain": cluster_swap(
                current, "N-corr", "N-plain", signed_mean),
            "mae_change_corr_minus_plain": cluster_swap(current, "N-corr", "N-plain", mae_delta),
            "per_seed": seed_summary,
        }

    # B: hard monotonicity comparison, five-seed ensemble.
    pred_dir = root / "Results/stage1/predictions"
    current = test[[*key, "run_id", "D"]].copy()
    for model in ("M-roll", "U-roll"):
        p = pd.read_csv(pred_dir / f"{model}_ensemble.csv")
        current = current.merge(p[[*key, "D_hat"]].rename(columns={"D_hat": model}), on=key,
                                validate="one_to_one")
    current = current.replace([np.inf, -np.inf], np.nan).dropna()
    def rho_gain(f, a, b):
        return rho(f.D, f[b]) - rho(f.D, f[a])
    def mae_gain(f, a, b):
        return float((np.abs(f[a] - f.D) - np.abs(f[b] - f.D)).mean())
    seed_summary = []
    for seed in range(5):
        seeded = test[[*key, "run_id", "D"]].copy()
        for model in ("M-roll", "U-roll"):
            p = pd.read_csv(pred_dir / f"{model}_seed{seed}.csv")
            seeded = seeded.merge(p[[*key, "D_hat"]].rename(columns={"D_hat": model}), on=key,
                                  validate="one_to_one")
        seeded = seeded.replace([np.inf, -np.inf], np.nan).dropna()
        seed_summary.append({"seed": seed,
            "rho_gain_U_minus_M": rho_gain(seeded, "M-roll", "U-roll"),
            "mae_reduction_U_minus_M": mae_gain(seeded, "M-roll", "U-roll")})
    report["hard_monotonicity"] = {
        "n_pairs": len(current), "n_events": int(current.event_id.nunique()),
        "rho_gain_U_minus_M": cluster_swap(current, "M-roll", "U-roll", rho_gain),
        "mae_reduction_U_minus_M": cluster_swap(current, "M-roll", "U-roll", mae_gain),
        "per_seed": seed_summary,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
