
"""Baseline 3: IDM calibrated using rollout speed RMSE."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


@dataclass
class IDMParameters:
    v0_mps: float
    T_s: float
    s0_m: float
    a_mps2: float
    b_mps2: float
    delta: float = 4.0


# Bounds specified in Configs/baselines.toml
IDM_BOUNDS = [
    (15.0, 45.0),  # desired speed v0
    (0.5, 4.0),    # time headway T
    (0.5, 8.0),    # minimum gap s0
    (0.1, 4.0),    # maximum acceleration a
    (0.1, 5.0),    # comfortable deceleration b
]

DELTA = 4.0
EPS = 1e-6


def idm_acceleration(gap, speed, dv, params):
    """
    Calculate IDM acceleration.

    Pair-table convention:
        dv = v_lead - v_follower

    Standard IDM closing speed is therefore -dv.
    """
    gap = max(float(gap), EPS)
    speed = max(float(speed), 0.0)

    desired_gap = params.s0_m + max(
        0.0,
        speed * params.T_s
        - speed * dv / (2.0 * np.sqrt(
            params.a_mps2 * params.b_mps2
        )),
    )

    acceleration = params.a_mps2 * (
        1.0
        - (speed / params.v0_mps) ** params.delta
        - (desired_gap / gap) ** 2
    )

    return acceleration


def prepare_rollout_chunks(train_df, dt=0.1):
    """
    Convert training rows into contiguous rollout chunks.

    Expected columns:
        run_id, chunk_id, t, gap, v, v_lead

    Only chunks with regular time intervals are retained.
    """
    required = {
        "run_id", "chunk_id", "t",
        "gap", "v", "v_lead",
    }
    missing = required - set(train_df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    chunks = []

    for _, group in train_df.groupby(
        ["run_id", "chunk_id"], sort=False
    ):
        group = group.sort_values("t").reset_index(drop=True)

        if len(group) < 2:
            continue

        times = group["t"].to_numpy(dtype=float)
        intervals = np.diff(times)

        if not np.allclose(intervals, dt, atol=0.02):
            continue

        values = group[
            ["gap", "v", "v_lead"]
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            continue

        chunks.append(values)

    if not chunks:
        raise ValueError(
            "No valid rollout chunks found. "
            "Check the training split and time intervals."
        )

    return chunks


def rollout_speed_errors(chunks, params, dt=0.1):
    """
    Replay each recorded leader and simulate its follower.

    Returns concatenated predicted and recorded follower speeds.
    """
    all_predictions = []
    all_targets = []

    for chunk in chunks:
        gap = float(chunk[0, 0])
        follower_speed = max(float(chunk[0, 1]), 0.0)

        # The initial speed is observed, not predicted.
        for i in range(len(chunk) - 1):
            leader_speed = float(chunk[i, 2])
            next_leader_speed = float(chunk[i + 1, 2])

            # dv = leader speed - follower speed
            dv = leader_speed - follower_speed

            acceleration = idm_acceleration(
                gap, follower_speed, dv, params
            )

            # Semi-implicit Euler integration.
            next_follower_speed = max(
                0.0,
                follower_speed + acceleration * dt
            )

            # Update gap using the next recorded leader speed.
            next_gap = gap + (
                next_leader_speed - next_follower_speed
            ) * dt

            all_predictions.append(next_follower_speed)
            all_targets.append(float(chunk[i + 1, 1]))

            follower_speed = next_follower_speed
            gap = next_gap

    return (
        np.asarray(all_predictions, dtype=float),
        np.asarray(all_targets, dtype=float),
    )


def calibrate_idm(train_df, controller_type, dt=0.1):
    """
    Fit one IDM parameter set for one controller type.

    train_df must already contain only that controller type's
    training rows. Validation and test rows must not be included.
    """
    chunks = prepare_rollout_chunks(train_df, dt=dt)

    def objective(values):
        params = IDMParameters(
            v0_mps=values[0],
            T_s=values[1],
            s0_m=values[2],
            a_mps2=values[3],
            b_mps2=values[4],
            delta=DELTA,
        )

        predictions, targets = rollout_speed_errors(
            chunks, params, dt=dt
        )

        if len(predictions) == 0:
            return float("inf")

        return float(np.sqrt(np.mean(
            (predictions - targets) ** 2
        )))

    result = differential_evolution(
        objective,
        bounds=IDM_BOUNDS,
        seed=0,
        polish=True,
    )

    params = IDMParameters(
        v0_mps=float(result.x[0]),
        T_s=float(result.x[1]),
        s0_m=float(result.x[2]),
        a_mps2=float(result.x[3]),
        b_mps2=float(result.x[4]),
        delta=DELTA,
    )

    return {
        "controller_type": controller_type,
        "parameters": asdict(params),
        "speed_rmse": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "parameters_at_bound": {
            name: bool(
                np.isclose(value, lower, atol=1e-4)
                or np.isclose(value, upper, atol=1e-4)
            )
            for name, value, (lower, upper) in zip(
                ["v0_mps", "T_s", "s0_m", "a_mps2", "b_mps2"],
                result.x,
                IDM_BOUNDS,
            )
        },
    }

def calibrate_all_idm(datasets, dt=0.1):
    """Calibrate one IDM model for each controller type."""

    results = {}

    for controller_type in ["human", "ACC-min", "ACC-max"]:
        dataset = datasets[controller_type]

        print(f"\nCalibrating IDM for {controller_type}...")
        print(f"Training rows: {len(dataset.train)}")

        result = calibrate_idm(
            train_df=dataset.train,
            controller_type=controller_type,
            dt=dt,
        )

        results[controller_type] = result

        print(f"Speed RMSE: {result['speed_rmse']:.4f}")
        print(f"Parameters: {result['parameters']}")
        print(f"Optimizer success: {result['success']}")
        print(f"Parameters at bounds: {result['parameters_at_bound']}")

    return results
def run_idm_calibration(pairs, split_labels):
    from .training_data import prepare_all_datasets

    datasets = prepare_all_datasets(pairs, split_labels)
    return calibrate_all_idm(datasets)
def main():
    import pandas as pd
    from .config import load_config, resolve
    from .splits import assign_split

    data_config = load_config("Configs/data.toml")

    pairs_path = resolve(data_config["paths"]["pairs"])
    pairs = pd.read_parquet(pairs_path)

    split_config = load_config(
        "Configs/splits/by_run_time_blocks.toml"
    )

    split_labels = assign_split(pairs, split_config)

    results = run_idm_calibration(pairs, split_labels)

    import json
    from pathlib import Path

    output_dir = resolve("Results/models/baseline3_idm")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    output_path = Path(output_dir) / "idm_parameters.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nIDM calibration results saved to: {output_path}")


if __name__ == "__main__":
    main()

