"""Split-safe arrays for acceleration training; no normalization before splitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from phantomjam.config import load_config, repo_root
from phantomjam.splits import assign_split

TYPES = ("human", "ACC-min", "ACC-max")
FEATURES = ("gap", "dv", "v")


def learning_splits(pairs, validation_blocks=True):
    """Preserve registered test, reserve baseline-registered human/max validation blocks."""
    pairs = pairs.copy()
    pairs["split"] = assign_split(pairs, load_config("Configs/splits/by_run_time_blocks.toml"))
    pairs["registered_split"] = pairs["split"]
    if validation_blocks:
        cfg = load_config("Configs/baselines.toml")["baseline5_cf_stability_mlp"]["early_stopping"]
        for typ in ("human", "ACC-max"):
            train = pairs[(pairs["split"] == "train") & (pairs.controller_type == typ)]
            for run, r in train.groupby("run_id", observed=True):
                cut = r.t.min() + (1 - cfg["time_block_fraction"]) * (r.t.max() - r.t.min())
                spans = r.groupby("chunk_id", observed=True).t.agg(["min", "max"])
                lab = pd.Series("excluded", index=spans.index, dtype=object)
                lab[spans["max"] <= cut - cfg["time_block_buffer_s"]] = "train"
                lab[spans["min"] >= cut] = "val"
                pairs.loc[r.index, "split"] = r.chunk_id.map(lab)
    return pairs


def frame_arrays(frame):
    c = frame.controller_type.astype(str).map({t: i for i, t in enumerate(TYPES)})
    if c.isna().any():
        raise ValueError("Unknown controller type in primary training data")
    return {"x": frame[list(FEATURES)].to_numpy(np.float32),
            "y": frame.a.to_numpy(np.float32), "c": c.to_numpy(np.int64), "frame": frame}


def load_learning_data(root=None, validation_blocks=True):
    root = Path(root) if root else repo_root()
    pairs = pd.read_parquet(root / "Data/processed/astazero/pairs.parquet")
    pairs = learning_splits(pairs, validation_blocks)
    events = pd.read_parquet(root / "Data/processed/astazero/events_v4.parquet")
    out = {"pairs": pairs, "events": events, "types": TYPES}
    for split in ("train", "val", "test"):
        out[split] = frame_arrays(pairs[pairs.split == split].copy())
        if not len(out[split]["x"]):
            raise ValueError(f"Empty {split} set")
    return out


def validate_frozen_counts(events):
    """Validate reconstruction without changing labels or excluding problematic events."""
    e = events[events.D.notna()]
    test = e[e.split == "test"]
    actual = {"events": int(events.event_id.nunique()), "valid_pairs": len(e),
              "labels": e.label_105.value_counts(dropna=False).to_dict(),
              "test_events": int(test.event_id.nunique()), "test_pairs": len(test),
              "test_labels": test.label_105.value_counts(dropna=False).to_dict()}
    assert actual["events"] == 59 and actual["valid_pairs"] == 234, actual
    assert (e.label_105 == 1).sum() == 171 and (e.label_105 == 0).sum() == 14, actual
    assert e.label_105.isna().sum() == 49, actual
    assert actual["test_events"] == 21 and len(test) == 84, actual
    assert (test.label_105 == 1).sum() == 63 and (test.label_105 == 0).sum() == 7, actual
    assert test.label_105.isna().sum() == 14, actual
    return actual
