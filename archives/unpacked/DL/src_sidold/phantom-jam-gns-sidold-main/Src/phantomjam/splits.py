"""Train / val / test assignment for the pair table, driven by Configs/splits/*.toml.

Assignments are made per chunk (every row of a chunk gets the same label), so no chunk straddles
two splits. Labels: "train", "val", "test", "excluded" (time-block buffer).

Usage:  python -m phantomjam.splits  (prints per-type row counts for every split config)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phantomjam.config import load_config, repo_root, resolve

SPLIT_LABELS = ("train", "val", "test", "excluded")


def _by_key(values: pd.Series, test: list, val: list) -> pd.Series:
    out = pd.Series("train", index=values.index, dtype=object)
    out[values.isin(val)] = "val"
    out[values.isin(test)] = "test"
    return out


def _check_known(values: pd.Series, names: list, what: str) -> None:
    unknown = set(names) - set(values.astype(str).unique())
    if unknown:
        raise ValueError(f"split config names unknown {what}: {sorted(unknown)}")


def time_block_labels(pairs: pd.DataFrame, run: str, test_fraction: float,
                      buffer_s: float) -> pd.Series:
    """Per-row labels for one block-split run: train chunks end before cut - buffer, test chunks
    start at or after the cut; any chunk in between is excluded."""
    r = pairs[pairs["run_id"] == run]
    t0, t1 = r["t"].min(), r["t"].max()
    cut = t0 + (1.0 - test_fraction) * (t1 - t0)
    span = r.groupby("chunk_id", observed=True)["t"].agg(["min", "max"])
    lab = pd.Series("excluded", index=span.index, dtype=object)
    lab[span["max"] <= cut - buffer_s] = "train"
    lab[span["min"] >= cut] = "test"
    return r["chunk_id"].map(lab).astype(object)


def assign_split(pairs: pd.DataFrame, cfg: dict, holdout_vehicle: str | None = None) -> pd.Series:
    """Return a split label per row of `pairs` for one split config."""
    kind = cfg["kind"]
    if kind in ("runs", "runs_time_blocks"):
        _check_known(pairs["run_id"], cfg.get("test", []) + cfg.get("val", []), "runs")
        lab = _by_key(pairs["run_id"].astype(str), cfg.get("test", []), cfg.get("val", []))
        if kind == "runs_time_blocks":
            tb = cfg["time_blocks"]
            _check_known(pairs["run_id"], tb["runs"], "runs")
            overlap = set(tb["runs"]) & set(cfg.get("test", []) + cfg.get("val", []))
            if overlap:
                raise ValueError(f"runs both held out and block-split: {sorted(overlap)}")
            for run in tb["runs"]:
                m = pairs["run_id"] == run
                lab[m] = time_block_labels(pairs, run, tb["test_fraction"], tb["buffer_s"])
        return lab
    if kind == "days":
        _check_known(pairs["date"], cfg.get("test", []) + cfg.get("val", []), "dates")
        return _by_key(pairs["date"].astype(str), cfg.get("test", []), cfg.get("val", []))
    if kind == "lovo":
        veh = holdout_vehicle or cfg["holdout_vehicle"]
        _check_known(pairs["follower_vehicle"], [veh], "vehicles")
        return _by_key(pairs["follower_vehicle"].astype(str), [veh], [])
    raise ValueError(f"unknown split kind {kind!r}")


def lovo_folds(pairs: pd.DataFrame, cfg: dict):
    """Yield (vehicle, labels) for every follower vehicle."""
    for veh in sorted(pairs["follower_vehicle"].astype(str).unique()):
        yield veh, assign_split(pairs, cfg, holdout_vehicle=veh)


def split_counts(pairs: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Rows per controller type x split label."""
    tab = pd.crosstab(pairs["controller_type"].astype(str), labels)
    return tab.reindex(columns=[c for c in SPLIT_LABELS if c in tab.columns], fill_value=0)


def all_split_counts(pairs: pd.DataFrame, split_dir: str | Path = "Configs/splits") -> dict:
    out = {}
    for p in sorted(resolve(split_dir).glob("*.toml")):
        cfg = load_config(p)
        if cfg["kind"] == "lovo":
            for veh, lab in lovo_folds(pairs, cfg):
                out[f"{cfg['name']}[{veh}]"] = split_counts(pairs, lab)
        else:
            out[cfg["name"]] = split_counts(pairs, assign_split(pairs, cfg))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Per-type row counts for every split config")
    ap.add_argument("--data-config", default="Configs/data.toml")
    args = ap.parse_args(argv)
    pairs = pd.read_parquet(resolve(load_config(args.data_config)["paths"]["pairs"]))
    for name, tab in all_split_counts(pairs).items():
        print(f"\n== {name}\n{tab.to_string()}")


if __name__ == "__main__":
    main()
