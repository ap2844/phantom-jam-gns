
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config, resolve
from .splits import assign_split


INPUT_COLUMNS = ["gap", "dv", "v"]
TARGET_COLUMN = "a"

CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]

EARLY_STOPPING_RUNS = {
    "human": "2019-07-04_platoon3",
    "ACC-max": "2019-07-04_platoon4",
}

EARLY_STOPPING_FRACTION = 0.15
EARLY_STOPPING_BUFFER_S = 60.0


@dataclass
class ControllerDataset:
    controller_type: str
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame
    buffer: pd.DataFrame
    input_mean: np.ndarray
    input_std: np.ndarray
    validation_source: str

    def tensors(self, frame):
        """Convert a dataframe into model input and acceleration tensors."""
        x = torch.tensor(
            frame[INPUT_COLUMNS].to_numpy(dtype=np.float32),
            dtype=torch.float32,
        )
        y = torch.tensor(
            frame[TARGET_COLUMN].to_numpy(dtype=np.float32),
            dtype=torch.float32,
        )
        return x, y

    def training_chunks(self):
        """Return training chunks in time order for rollout training."""
        chunks = []

        for _, chunk in self.train.groupby(
            ["run_id", "chunk_id"], sort=False
        ):
            chunk = chunk.sort_values("t").reset_index(drop=True)
            chunks.append(chunk)

        return chunks


def carve_early_stopping_block(
    frame,
    controller_type,
    run_id,
    fraction=EARLY_STOPPING_FRACTION,
    buffer_s=EARLY_STOPPING_BUFFER_S,
):
    """
    Carve an early-stopping time block out of the base training split.

    Whole chunks are retained or removed; individual rows are never split.
    The final fraction of the eligible training time span is used for
    early stopping. Chunks close to the boundary are placed in a buffer.
    """
    eligible = frame[
        (frame["controller_type"] == controller_type)
        & (frame["run_id"] == run_id)
        & (frame["_base_split"] == "train")
    ].copy()

    if eligible.empty:
        raise ValueError(
            f"No training rows found for {controller_type} in {run_id}"
        )

    spans = (
        eligible.groupby(["run_id", "chunk_id"])["t"]
        .agg(start="min", end="max")
    )

    t0 = spans["start"].min()
    t1 = spans["end"].max()
    cutoff = t0 + (1.0 - fraction) * (t1 - t0)

    early_keys = set(
        spans.index[spans["start"] >= cutoff]
    )

    buffer_keys = set(
        spans.index[
            (spans["start"] < cutoff)
            & (spans["end"] > cutoff - buffer_s)
        ]
    )

    def chunk_key(row):
        return (row["run_id"], row["chunk_id"])

    controller_rows = frame[
        (frame["controller_type"] == controller_type)
        & (frame["run_id"] == run_id)
        & (frame["_base_split"] == "train")
    ]

    keys = controller_rows.apply(chunk_key, axis=1)

    early_indices = controller_rows.index[
        keys.isin(early_keys)
    ]
    buffer_indices = controller_rows.index[
        keys.isin(buffer_keys)
    ]

    early = frame.loc[early_indices].copy()
    buffer = frame.loc[buffer_indices].copy()

    return early, buffer


def prepare_controller_data(frame, controller_type):
    """Prepare train, validation, test and normalization statistics."""

    controller = frame[
        frame["controller_type"] == controller_type
    ].copy()

    if controller.empty:
        raise ValueError(f"No rows found for {controller_type}")

    early_stopping = pd.DataFrame(columns=controller.columns)
    buffer = pd.DataFrame(columns=controller.columns)

    # ACC-min uses the configured validation run (platoon8).
    if controller_type == "ACC-min":
        validation = controller[
            controller["_base_split"] == "val"
        ].copy()
        validation_source = "configured validation split"

    # Human and ACC-max use their specified time-block validation sets.
    else:
        run_id = EARLY_STOPPING_RUNS[controller_type]

        early_stopping, buffer = carve_early_stopping_block(
            controller,
            controller_type,
            run_id,
        )

        validation = early_stopping.copy()
        validation_source = f"time-block validation: {run_id}"

    # Only base training rows can enter gradient training.
    train = controller[
        controller["_base_split"] == "train"
    ].copy()

    # Remove early-stopping and boundary-buffer chunks.
    train = train.drop(
        index=early_stopping.index.union(buffer.index)
    )

    test = controller[
        controller["_base_split"] == "test"
    ].copy()

    excluded = controller[
        controller["_base_split"] == "excluded"
    ].copy()

    if train.empty:
        raise ValueError(
            f"Training set is empty for {controller_type}"
        )

    # Calculate normalization statistics from gradient-training data only.
    x_train = train[INPUT_COLUMNS].to_numpy(dtype=np.float64)

    input_mean = x_train.mean(axis=0)
    input_std = x_train.std(axis=0)

    if not np.all(np.isfinite(input_mean)):
        raise ValueError(f"Non-finite input mean for {controller_type}")

    if not np.all(np.isfinite(input_std)):
        raise ValueError(f"Non-finite input std for {controller_type}")

    if np.any(input_std <= 1e-8):
        raise ValueError(
            f"Zero or near-zero input std for {controller_type}: "
            f"{input_std}"
        )

    return ControllerDataset(
        controller_type=controller_type,
        train=train,
        validation=validation,
        test=test,
        excluded=excluded,
        buffer=buffer,
        input_mean=input_mean.astype(np.float32),
        input_std=input_std.astype(np.float32),
        validation_source=validation_source,
    )


def prepare_all_datasets(pairs, split_labels):
    """Prepare independent datasets for all three controller types."""

    if len(pairs) != len(split_labels):
        raise ValueError("Split labels and pair table have different lengths")

    frame = pairs.copy()
    frame["_base_split"] = split_labels.reindex(frame.index)

    required_columns = (
        INPUT_COLUMNS
        + [TARGET_COLUMN, "controller_type", "run_id", "chunk_id", "t"]
    )

    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing pair-table columns: {sorted(missing)}")

    if frame["_base_split"].isna().any():
        raise ValueError("Some rows have no assigned base split")

    datasets = {}

    for controller_type in CONTROLLER_TYPES:
        datasets[controller_type] = prepare_controller_data(
            frame,
            controller_type,
        )

    return datasets


def main():
    data_cfg = load_config("Configs/data.toml")
    split_cfg = load_config(
        "Configs/splits/by_run_time_blocks.toml"
    )

    pairs_path = resolve(data_cfg["paths"]["pairs"])
    pairs = pd.read_parquet(pairs_path)

    split_labels = assign_split(pairs, split_cfg)

    datasets = prepare_all_datasets(pairs, split_labels)

    print("\nTRAINING DATA SUMMARY")
    print("=" * 65)

    for name, data in datasets.items():
        print(f"\nController: {name}")
        print(f"  Training rows:       {len(data.train):,}")
        print(f"  Validation rows:     {len(data.validation):,}")
        print(f"  Test rows:           {len(data.test):,}")
        print(f"  Excluded rows:       {len(data.excluded):,}")
        print(f"  Buffer rows:         {len(data.buffer):,}")
        print(f"  Validation source:   {data.validation_source}")
        print(f"  Input mean:          {data.input_mean}")
        print(f"  Input std:           {data.input_std}")
        print(f"  Training chunks:     {len(data.training_chunks())}")

    print("\nData preparation completed.")

if __name__ == "__main__":
    main()
