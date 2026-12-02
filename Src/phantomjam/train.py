
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import load_config, resolve
from .monotone_mlp import MonotoneAccelerationMLP
from .training_data import prepare_all_datasets


INPUT_COLUMNS = ["gap", "dv", "v"]

ROLLOUT_COLUMNS = ["x", "v", "x_lead", "v_lead", "t"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(configured_device):
    if configured_device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(configured_device)


def make_rollout_chunks(frame, dt):
    """
    Prepare independent, time-ordered chunks for autoregressive rollout.

    Each segment needs 81 samples:
        1 initial state + 30 warm-up steps + 50 scored steps.
    """
    chunks = []

    for _, group in frame.groupby(
        ["run_id", "chunk_id"], sort=False
    ):
        group = group.sort_values("t")

        if len(group) < 81:
            continue

        times = group["t"].to_numpy(dtype=np.float32)

        # Do not roll across missing or irregular time steps.
        if not np.allclose(np.diff(times), dt, atol=0.02):
            continue

        values = group[
            ROLLOUT_COLUMNS
        ].to_numpy(dtype=np.float32)

        chunks.append(values)

    return chunks


def sample_rollout_segments(chunks, count, rng):
    """Randomly sample count segments of 81 consecutive samples."""
    if not chunks:
        raise ValueError("No valid rollout chunks of at least 81 rows")

    segments = []

    for _ in range(count):
        chunk = chunks[rng.integers(0, len(chunks))]
        start = rng.integers(0, len(chunk) - 80)
        segments.append(chunk[start:start + 81])

    return np.stack(segments)


def fixed_validation_segments(chunks, count=256):
    """Select reproducible validation segments."""
    candidates = []

    for chunk in chunks:
        last_start = len(chunk) - 81

        if last_start < 0:
            continue

        # Spread validation windows across each available chunk.
        starts = np.linspace(
            0, last_start, num=min(4, last_start + 1), dtype=int
        )

        for start in starts:
            candidates.append(chunk[start:start + 81])

    if not candidates:
        raise ValueError("No valid rollout segments in validation data")

    if len(candidates) > count:
        indices = np.linspace(
            0, len(candidates) - 1, count, dtype=int
        )
        candidates = [candidates[i] for i in indices]

    return np.stack(candidates)


def rollout_loss(
    model,
    segments,
    input_std,
    dt,
    warmup_steps,
    device,
):
    """
    Autoregressively simulate the follower while keeping the recorded
    leader trajectory fixed.

    The loss is calculated over the 50 steps after the 30-step warm-up.
    It combines normalized follower-speed and gap errors.
    """
    data = torch.as_tensor(
        segments, dtype=torch.float32, device=device
    )

    # Columns: X, V, X_lead, v_lead, t
    x_true = data[:, :, 0]
    v_true = data[:, :, 1]
    x_lead = data[:, :, 2]
    v_lead = data[:, :, 3]

    # Start each simulation at the recorded initial follower state.
    x_pred = x_true[:, 0]
    v_pred = v_true[:, 0]

    gap_scale = float(input_std[0])
    speed_scale = float(input_std[2])

    speed_errors = []
    gap_errors = []

    # 80 transitions: 30 warm-up + 50 scored.
    for step in range(80):
        gap = x_lead[:, step] - x_pred
        dv = v_lead[:, step] - v_pred

        model_input = torch.stack(
            [gap, dv, v_pred], dim=1
        )

        acceleration = model(model_input)

        # Semi-implicit Euler: update speed before position.
        v_pred = torch.clamp(
            v_pred + acceleration * dt, min=0.0
        )
        x_pred = x_pred + v_pred * dt

        # Ignore the first 30 transitions in the rollout loss.
        if step >= warmup_steps:
            true_next_speed = v_true[:, step + 1]
            true_next_gap = (
                x_lead[:, step + 1] - x_true[:, step + 1]
            )
            predicted_next_gap = (
                x_lead[:, step + 1] - x_pred
            )

            speed_errors.append(
                ((v_pred - true_next_speed) / speed_scale) ** 2
            )
            gap_errors.append(
                ((predicted_next_gap - true_next_gap) / gap_scale) ** 2
            )

    speed_loss = torch.stack(speed_errors).mean()
    gap_loss = torch.stack(gap_errors).mean()

    return 0.5 * (speed_loss + gap_loss)


def acceleration_loss(model, frame, batch_size, device, rng):
    """One-step acceleration prediction MSE."""
    indices = rng.integers(
        0, len(frame), size=batch_size
    )
    batch = frame.iloc[indices]

    x = torch.as_tensor(
        batch[INPUT_COLUMNS].to_numpy(dtype=np.float32),
        device=device,
    )
    y = torch.as_tensor(
        batch["a"].to_numpy(dtype=np.float32),
        device=device,
    )

    prediction = model(x)
    return F.mse_loss(prediction, y)


@torch.no_grad()
def validation_losses(
    model,
    dataset,
    validation_chunks,
    dt,
    warmup_steps,
    device,
    input_std,
    rollout_count=256,
):
    """Evaluate both losses without updating model parameters."""
    model.eval()

    x = torch.as_tensor(
        dataset.validation[INPUT_COLUMNS].to_numpy(
            dtype=np.float32
        ),
        device=device,
    )
    y = torch.as_tensor(
        dataset.validation["a"].to_numpy(dtype=np.float32),
        device=device,
    )

    predictions = []

    for start in range(0, len(x), 8192):
        predictions.append(model(x[start:start + 8192]))

    acceleration_val = F.mse_loss(
        torch.cat(predictions), y
    )

    segments = fixed_validation_segments(
        validation_chunks, count=rollout_count
    )

    rollout_val = rollout_loss(
        model=model,
        segments=segments,
        input_std=input_std,
        dt=dt,
        warmup_steps=warmup_steps,
        device=device,
    )

    return (
        float(acceleration_val.item()),
        float(rollout_val.item()),
    )


def train_one_model(
    dataset,
    train_config,
    dt,
    seed,
    output_dir,
    device,
    model_factory=None,
):
    """model_factory(input_mean=, input_std=) -> nn.Module; default is the monotone drift MLP."""
    set_seed(seed)

    model = (model_factory or MonotoneAccelerationMLP)(
        input_mean=dataset.input_mean,
        input_std=dataset.input_std,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_config["lr"]),
        weight_decay=float(train_config["weight_decay"]),
    )

    train_chunks = make_rollout_chunks(dataset.train, dt)
    validation_chunks = make_rollout_chunks(
        dataset.validation, dt
    )

    if not train_chunks:
        raise ValueError(
            f"No training rollout chunks for {dataset.controller_type}"
        )

    if not validation_chunks:
        raise ValueError(
            f"No validation rollout chunks for {dataset.controller_type}"
        )

    batch_size = int(train_config["batch_size"])
    steps_per_epoch = int(train_config["steps_per_epoch"])
    max_epochs = int(train_config["max_epochs"])
    patience = int(train_config["patience"])

    warmup_steps = int(train_config["warmup_samples"])
    horizon = int(train_config["rollout_horizon_steps"])
    rollout_count = int(train_config["rollout_segments"])

    acc_weight = float(train_config["acc_weight"])
    rollout_weight = float(train_config["rollout_weight"])
    grad_clip = float(train_config["grad_clip"])

    rng = np.random.default_rng(seed)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()

        epoch_acc = []
        epoch_rollout = []
        epoch_total = []

        for _ in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)

            # One-step supervised acceleration loss.
            acc = acceleration_loss(
                model, dataset.train, batch_size, device, rng
            )

            # Autoregressive rollout loss.
            segments = sample_rollout_segments(
                train_chunks, rollout_count, rng
            )

            roll = rollout_loss(
                model=model,
                segments=segments,
                input_std=dataset.input_std,
                dt=dt,
                warmup_steps=warmup_steps,
                device=device,
            )

            total = (
                acc_weight * acc
                + rollout_weight * roll
            )

            total.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )

            optimizer.step()

            epoch_acc.append(acc.item())
            epoch_rollout.append(roll.item())
            epoch_total.append(total.item())

        acc_val, rollout_val = validation_losses(
            model=model,
            dataset=dataset,
            validation_chunks=validation_chunks,
            dt=dt,
            warmup_steps=warmup_steps,
            device=device,
            input_std=dataset.input_std,
            rollout_count=rollout_count,
        )

        total_val = (
            acc_weight * acc_val
            + rollout_weight * rollout_val
        )

        history.append({
            "epoch": epoch,
            "train_acc": float(np.mean(epoch_acc)),
            "train_rollout": float(np.mean(epoch_rollout)),
            "train_total": float(np.mean(epoch_total)),
            "val_acc": acc_val,
            "val_rollout": rollout_val,
            "val_total": total_val,
        })

        print(
            f"{dataset.controller_type} | seed {seed} | "
            f"epoch {epoch:03d}/{max_epochs} | "
            f"train={np.mean(epoch_total):.5f} | "
            f"val={total_val:.5f} | "
            f"acc_val={acc_val:.5f} | "
            f"rollout_val={rollout_val:.5f}"
        )

        if total_val < best_val_loss:
            best_val_loss = total_val
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best validation loss={best_val_loss:.6f}"
            )
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")

    model.load_state_dict(best_state)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        output_dir
        / f"{dataset.controller_type}_seed_{seed}.pt"
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_mean": dataset.input_mean,
        "input_std": dataset.input_std,
        "controller_type": dataset.controller_type,
        "seed": seed,
        "best_validation_loss": best_val_loss,
        "history": history,
    }, checkpoint_path)

    history_path = checkpoint_path.with_suffix(".csv")
    pd.DataFrame(history).to_csv(history_path, index=False)

    print(f"Saved best model: {checkpoint_path}")

    return model, history


def main():
    data_config = load_config("Configs/data.toml")
    baseline_config = load_config("Configs/baselines.toml")

    train_config = baseline_config[
        "baseline5_cf_stability_mlp"
    ]["train"]

    dt = float(data_config["sampling"]["dt"])
    device = get_device(train_config["device"])

    print(f"Training device: {device}")
    print(f"Time step: {dt}")

    pairs_path = resolve(data_config["paths"]["pairs"])
    pairs = pd.read_parquet(pairs_path)

    split_config = load_config(
        "Configs/splits/by_run_time_blocks.toml"
    )

    from .splits import assign_split

    split_labels = assign_split(pairs, split_config)
    datasets = prepare_all_datasets(pairs, split_labels)

    output_dir = resolve(
        "Results/models/baseline5_cf_stability_mlp"
    )

    # Five independent runs: seeds 0 through 4.
    seeds = range(
        int(train_config["seed"]),
        int(train_config["seed"]) + 5,
    )

    for controller_type, dataset in datasets.items():
        print("\n" + "=" * 70)
        print(f"TRAINING CONTROLLER: {controller_type}")
        print("=" * 70)

        for seed in seeds:
            train_one_model(
                dataset=dataset,
                train_config=train_config,
                dt=dt,
                seed=seed,
                output_dir=output_dir,
                device=device,
            )

    print("\nAll controller models and seeds completed.")


if __name__ == "__main__":
    main()
