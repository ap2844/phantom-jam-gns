"""Torch-free port of Subhi's data split (src_main training_data.py) and validation objective
(src_main train.py: make_rollout_chunks, fixed_validation_segments, rollout_loss, validation_losses).

Logic is copied statement-for-statement; only torch tensors are replaced by float32 numpy arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from phantomjam.config import load_config
from phantomjam.splits import assign_split

INPUT_COLUMNS = ["gap", "dv", "v"]
CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]
EARLY_STOPPING_RUNS = {"human": "2019-07-04_platoon3", "ACC-max": "2019-07-04_platoon4"}
EARLY_STOPPING_FRACTION = 0.15
EARLY_STOPPING_BUFFER_S = 60.0
ROLLOUT_COLUMNS = ["x", "v", "x_lead", "v_lead", "t"]
DT = 0.1  # Configs/data.toml sampling.dt


@dataclass
class ControllerData:
    controller_type: str
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame
    buffer: pd.DataFrame
    input_mean: np.ndarray
    input_std: np.ndarray
    validation_source: str


def carve_early_stopping_block(frame, controller_type, run_id, fraction=EARLY_STOPPING_FRACTION,
                               buffer_s=EARLY_STOPPING_BUFFER_S):
    eligible = frame[(frame["controller_type"] == controller_type) & (frame["run_id"] == run_id)
                     & (frame["_base_split"] == "train")].copy()
    if eligible.empty:
        raise ValueError(f"No training rows found for {controller_type} in {run_id}")
    spans = eligible.groupby(["run_id", "chunk_id"], observed=True)["t"].agg(start="min", end="max")
    t0, t1 = spans["start"].min(), spans["end"].max()
    cutoff = t0 + (1.0 - fraction) * (t1 - t0)
    early_keys = set(spans.index[spans["start"] >= cutoff])
    buffer_keys = set(spans.index[(spans["start"] < cutoff) & (spans["end"] > cutoff - buffer_s)])
    rows = frame[(frame["controller_type"] == controller_type) & (frame["run_id"] == run_id)
                 & (frame["_base_split"] == "train")]
    keys = pd.MultiIndex.from_arrays([rows["run_id"].astype(str), rows["chunk_id"].astype(str)])
    early_keys = {(str(a), str(b)) for a, b in early_keys}
    buffer_keys = {(str(a), str(b)) for a, b in buffer_keys}
    early = frame.loc[rows.index[keys.isin(early_keys)]].copy()
    buf = frame.loc[rows.index[keys.isin(buffer_keys)]].copy()
    return early, buf


def prepare_controller_data(frame, controller_type) -> ControllerData:
    controller = frame[frame["controller_type"] == controller_type].copy()
    if controller.empty:
        raise ValueError(f"No rows found for {controller_type}")
    early = pd.DataFrame(columns=controller.columns)
    buffer = pd.DataFrame(columns=controller.columns)
    if controller_type == "ACC-min":
        validation = controller[controller["_base_split"] == "val"].copy()
        source = "configured validation split"
    else:
        run_id = EARLY_STOPPING_RUNS[controller_type]
        early, buffer = carve_early_stopping_block(controller, controller_type, run_id)
        validation = early.copy()
        source = f"time-block validation: {run_id}"
    train = controller[controller["_base_split"] == "train"].copy()
    train = train.drop(index=early.index.union(buffer.index))
    test = controller[controller["_base_split"] == "test"].copy()
    excluded = controller[controller["_base_split"] == "excluded"].copy()
    if train.empty:
        raise ValueError(f"Training set is empty for {controller_type}")
    x_train = train[INPUT_COLUMNS].to_numpy(dtype=np.float64)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 1e-8)):
        raise ValueError(f"bad input statistics for {controller_type}")
    return ControllerData(controller_type, train, validation, test, excluded, buffer,
                          mean.astype(np.float32), std.astype(np.float32), source)


def prepare_all(pairs: pd.DataFrame, split_labels: pd.Series) -> dict:
    if len(pairs) != len(split_labels):
        raise ValueError("Split labels and pair table have different lengths")
    frame = pairs.copy()
    frame["_base_split"] = split_labels.reindex(frame.index)
    if frame["_base_split"].isna().any():
        raise ValueError("Some rows have no assigned base split")
    return {c: prepare_controller_data(frame, c) for c in CONTROLLER_TYPES}


def build_datasets(pairs: pd.DataFrame) -> dict:
    cfg = load_config("Configs/splits/by_run_time_blocks.toml")
    return prepare_all(pairs, assign_split(pairs, cfg))


# ------------------------------------------------------------ rollout validation objective
def make_rollout_chunks(frame: pd.DataFrame, dt: float = DT, order: str = "appearance") -> list:
    """Subhi: groupby(["run_id","chunk_id"], sort=False); >=81 rows; regular dt grid (atol .02)."""
    chunks = []
    gb = frame.groupby(["run_id", "chunk_id"], sort=(order == "sorted"), observed=True)
    for _, group in gb:
        group = group.sort_values("t")
        if len(group) < 81:
            continue
        times = group["t"].to_numpy(dtype=np.float32)
        if not np.allclose(np.diff(times), dt, atol=0.02):
            continue
        chunks.append(group[ROLLOUT_COLUMNS].to_numpy(dtype=np.float32))
    return chunks


def fixed_validation_segments(chunks, count=256):
    candidates = []
    for chunk in chunks:
        last_start = len(chunk) - 81
        if last_start < 0:
            continue
        starts = np.linspace(0, last_start, num=min(4, last_start + 1), dtype=int)
        for start in starts:
            candidates.append(chunk[start:start + 81])
    if not candidates:
        raise ValueError("No valid rollout segments in validation data")
    if len(candidates) > count:
        idx = np.linspace(0, len(candidates) - 1, count, dtype=int)
        candidates = [candidates[i] for i in idx]
    return np.stack(candidates)


def rollout_loss(net, segments, input_std, dt=DT, warmup_steps=30) -> float:
    """0.5*(speed_loss+gap_loss), 80 transitions, scored after `warmup_steps`; float32 throughout."""
    data = np.asarray(segments, dtype=np.float32)
    x_true, v_true, x_lead, v_lead = data[:, :, 0], data[:, :, 1], data[:, :, 2], data[:, :, 3]
    x_pred, v_pred = x_true[:, 0].copy(), v_true[:, 0].copy()
    dtf = np.float32(dt)
    gap_scale, speed_scale = np.float32(float(input_std[0])), np.float32(float(input_std[2]))
    speed_err, gap_err = [], []
    for step in range(80):
        gap = x_lead[:, step] - x_pred
        dv = v_lead[:, step] - v_pred
        a = net(np.stack([gap, dv, v_pred], axis=1))
        v_pred = np.maximum(v_pred + a * dtf, np.float32(0.0)).astype(np.float32)
        x_pred = (x_pred + v_pred * dtf).astype(np.float32)
        if step >= warmup_steps:
            true_gap = x_lead[:, step + 1] - x_true[:, step + 1]
            pred_gap = x_lead[:, step + 1] - x_pred
            speed_err.append(((v_pred - v_true[:, step + 1]) / speed_scale) ** 2)
            gap_err.append(((pred_gap - true_gap) / gap_scale) ** 2)
    speed_loss = np.stack(speed_err).mean(dtype=np.float32)
    gap_loss = np.stack(gap_err).mean(dtype=np.float32)
    return float(np.float32(0.5) * (speed_loss + gap_loss))


def validation_losses(net, dataset: ControllerData, input_std, rollout_count=256, order="appearance",
                      dtype=np.float32):
    """(acc_val, rollout_val): acc MSE over ALL validation rows, rollout over fixed segments."""
    x = dataset.validation[INPUT_COLUMNS].to_numpy(dtype=np.float32)
    y = dataset.validation["a"].to_numpy(dtype=np.float32)
    pred = np.concatenate([net(x[s:s + 8192]) for s in range(0, len(x), 8192)])
    acc = float(np.mean((pred.astype(np.float32) - y) ** 2, dtype=np.float32))
    segs = fixed_validation_segments(make_rollout_chunks(dataset.validation, DT, order), count=rollout_count)
    return acc, rollout_loss(net, segs, input_std), int(len(segs)), int(len(x))
