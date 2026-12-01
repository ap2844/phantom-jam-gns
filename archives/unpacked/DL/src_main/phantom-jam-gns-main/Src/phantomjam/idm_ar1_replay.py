
"""Baseline 4: Amendment 3 event-level stochastic IDM replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve
from .idm import IDMParameters, idm_acceleration


DT = 0.1
SEEDS = range(20)
CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]


def load_model_parameters():
    """Load fitted Baseline 3 IDM and Baseline 4 AR(1) parameters."""

    idm_path = resolve(
        "Results/models/baseline3_idm/idm_parameters.json"
    )
    ar1_path = resolve(
        "Results/models/baseline4_idm_ar1/ar1_parameters.json"
    )

    with open(idm_path) as f:
        idm_results = json.load(f)

    with open(ar1_path) as f:
        ar1_results = json.load(f)

    models = {}

    for ctype in CONTROLLER_TYPES:
        models[ctype] = {
            "idm": IDMParameters(
                **idm_results[ctype]["parameters"]
            ),
            "rho": float(ar1_results[ctype]["rho"]),
            "sigma": float(ar1_results[ctype]["sigma"]),
        }

    return models


def find_time_index(times, target):
    """Find a time-grid index, allowing small floating-point error."""

    if not np.isfinite(target):
        raise ValueError(f"Requested time is missing or invalid: {target}")

    idx = int(np.argmin(np.abs(times - float(target))))

    if not np.isclose(times[idx], float(target), atol=1e-5):
        raise ValueError(
            f"Time {target} is not on the pair-table time grid. "
            f"Nearest time is {times[idx]}."
        )

    return idx


def simulate_pair(
    pair,
    window_start,
    t_fall,
    search_end,
    idm_params,
    rho,
    sigma,
    rng,
):
    """
    Simulate one follower against its recorded direct leader.

    Initialize the follower at window_start using recorded speed and gap.
    Keep the recorded leader trajectory fixed.

    Amendment 3:
    - Search for the simulated follower minimum from t_fall.
    - Stop the search at foll_search_end, inclusive.
    - Retain the minimum even if the follower is still falling
      at the search boundary.
    """

    pair = pair.sort_values("t").reset_index(drop=True)

    times = pair["t"].to_numpy(dtype=float)
    follower_recorded_v = pair["v"].to_numpy(dtype=float)
    recorded_gap = pair["gap"].to_numpy(dtype=float)
    leader_x = pair["x_lead"].to_numpy(dtype=float)
    leader_v = pair["v_lead"].to_numpy(dtype=float)

    # Initialization, event-search start, and search boundary.
    start_idx = find_time_index(times, window_start)
    fall_idx = find_time_index(times, t_fall)
    end_idx = find_time_index(times, search_end)

    if not start_idx < fall_idx <= end_idx:
        raise ValueError(
            "Expected window_start < t_fall <= foll_search_end."
        )

    if not np.isfinite(follower_recorded_v[start_idx]):
        raise ValueError("Missing initial follower speed.")

    if not np.isfinite(recorded_gap[start_idx]):
        raise ValueError("Missing initial follower gap.")

    if not np.isfinite(leader_x[start_idx:end_idx + 1]).all():
        raise ValueError("Missing recorded leader positions.")

    if not np.isfinite(leader_v[start_idx:end_idx + 1]).all():
        raise ValueError("Missing recorded leader speeds.")

    n = end_idx - start_idx + 1

    simulated_v = np.empty(n, dtype=float)
    simulated_gap = np.empty(n, dtype=float)

    # Initialize at the beginning of the recorded replay window.
    simulated_v[0] = max(
        float(follower_recorded_v[start_idx]), 0.0
    )
    simulated_gap[0] = float(recorded_gap[start_idx])

    # Stationary initial distribution for the AR(1) residual.
    stationary_sd = sigma / np.sqrt(1.0 - rho**2)
    xi = float(rng.normal(0.0, stationary_sd))

    nonpositive_gaps = int(simulated_gap[0] <= 0.0)

    for j in range(n - 1):
        i = start_idx + j

        speed = simulated_v[j]
        gap = simulated_gap[j]

        # Pair-table convention: dv = leader speed - follower speed.
        dv = leader_v[i] - speed

        acceleration_idm = idm_acceleration(
            gap=gap,
            speed=speed,
            dv=dv,
            params=idm_params,
        )

        acceleration = acceleration_idm + xi

        # Semi-implicit Euler: update speed first.
        next_speed = max(
            0.0,
            speed + acceleration * DT,
        )

        # Recorded direct leader trajectory remains fixed.
        leader_displacement = leader_x[i + 1] - leader_x[i]

        # Update gap using the newly updated follower speed.
        next_gap = (
            gap + leader_displacement - next_speed * DT
        )

        simulated_v[j + 1] = next_speed
        simulated_gap[j + 1] = next_gap

        if next_gap <= 0.0:
            nonpositive_gaps += 1

        # AR(1) residual for the next time step.
        xi = rho * xi + float(rng.normal(0.0, sigma))

    # Local indices relative to the beginning of the simulation.
    fall_local = fall_idx - start_idx
    end_local = end_idx - start_idx

    # Amendment 3 search interval: [t_fall, foll_search_end].
    # Do not truncate the minimum if the simulated follower is
    # still falling at the search boundary.
    simulated_search = simulated_v[
        fall_local:end_local + 1
    ]

    if len(simulated_search) == 0:
        raise ValueError("Empty simulated follower search interval.")

    # Diagnostic: negative linear speed trend over the final
    # up-to-five seconds of the simulated trajectory.
    trend_n = min(len(simulated_v), 51)
    trend_speeds = simulated_v[-trend_n:]
    trend_times = np.arange(trend_n) * DT

    still_falling = bool(
        np.polyfit(trend_times, trend_speeds, 1)[0] < 0
    )

    return {
        "simulated_min_speed": float(simulated_search.min()),
        "simulated_fall_speed": float(simulated_v[fall_local]),
        "simulated_end_speed": float(simulated_v[end_local]),
        "nonpositive_gaps": nonpositive_gaps,
        "still_falling_at_boundary": still_falling,
    }


def replay_event_pair(pair, event_row, model, rng):
    """Replay one Amendment 3 event-pair for one random seed."""

    result = simulate_pair(
        pair=pair,
        window_start=event_row["window_start"],
        t_fall=event_row["t_fall"],
        search_end=event_row["foll_search_end"],
        idm_params=model["idm"],
        rho=model["rho"],
        sigma=model["sigma"],
        rng=rng,
    )

    follower_start = float(event_row["foll_start"])
    leader_depth = float(event_row["lead_depth"])

    if (
        not np.isfinite(follower_start)
        or not np.isfinite(leader_depth)
        or leader_depth <= 0.0
    ):
        return np.nan, result

    # Recorded follower starting-speed reference.
    simulated_depth = (
        follower_start - result["simulated_min_speed"]
    )

    dhat = simulated_depth / leader_depth

    return float(dhat), result


def run_baseline4_replay():
    """Replay all Amendment 3 test event-pairs for seeds 0-19."""

    pairs_path = resolve(
        "Data/processed/astazero/pairs.parquet"
    )
    events_path = resolve(
        "Data/processed/astazero/events_v4.parquet"
    )

    pairs = pd.read_parquet(pairs_path)
    events = pd.read_parquet(events_path)

    # Use the precomputed Amendment 3 event-pair table.
    test_events = events.loc[
        events["split"].eq("test")
    ].copy()

    if len(test_events) != 84:
        raise ValueError(
            f"Expected 84 Amendment 3 test event-pairs, "
            f"but found {len(test_events)}."
        )

    models = load_model_parameters()

    # Index pair trajectories by their actual identity.
    pair_groups = {
        key: group.copy()
        for key, group in pairs.groupby(
            ["run_id", "file", "position", "controller_type"],
            sort=False,
        )
    }

    output_rows = []

    for row_number, (_, event_row) in enumerate(
        test_events.iterrows()
    ):
        run_id = str(event_row["run_id"])
        file_name = str(event_row["file"])
        position = int(event_row["position"])
        ctype = str(event_row["controller_type"])

        output = {
            "campaign": event_row.get("campaign"),
            "run_id": run_id,
            "file": file_name,
            "event_id": event_row["event_id"],
            "unit_id": event_row.get("unit_id"),
            "position": position,
            "controller_type": ctype,
            "split": event_row["split"],
            "t_fall": event_row["t_fall"],
            "t_arr": event_row["t_arr"],
            "t_arr3": event_row.get("t_arr3"),
            "window_start": event_row["window_start"],
            "foll_search_end": event_row["foll_search_end"],
            "foll_start": event_row["foll_start"],
            "foll_depth": event_row["foll_depth"],
            "lead_depth": event_row["lead_depth"],
            "recorded_D": event_row["D"],
            "label": event_row["label"],
            "scored": event_row["scored"],
            "Dhat": np.nan,
            "valid_seeds": 0,
            "nonpositive_gap_count_mean": np.nan,
            "nonpositive_gap_count_total": np.nan,
            "still_falling_seed_count": 0,
            "replay_status": "not_started",
        }

        try:
            key = (run_id, file_name, position, ctype)

            if key not in pair_groups:
                raise KeyError(
                    f"No pair-table trajectory found for {key}."
                )

            if ctype not in models:
                raise KeyError(
                    f"No fitted model found for {ctype}."
                )

            pair = pair_groups[key]
            model = models[ctype]

            seed_predictions = []
            seed_gap_counts = []
            seed_still_falling = []

            for seed in SEEDS:
                # Reproducible random stream for each event-pair and seed.
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, row_number])
                )

                dhat, simulation = replay_event_pair(
                    pair=pair,
                    event_row=event_row,
                    model=model,
                    rng=rng,
                )

                output[f"Dhat_seed_{seed}"] = dhat
                seed_predictions.append(dhat)

                seed_gap_counts.append(
                    simulation["nonpositive_gaps"]
                )

                seed_still_falling.append(
                    simulation["still_falling_at_boundary"]
                )

            valid = np.asarray(
                seed_predictions, dtype=float
            )
            valid = valid[np.isfinite(valid)]

            output["Dhat"] = (
                float(valid.mean()) if len(valid) else np.nan
            )
            output["valid_seeds"] = int(len(valid))

            output["nonpositive_gap_count_mean"] = float(
                np.mean(seed_gap_counts)
            )
            output["nonpositive_gap_count_total"] = int(
                np.sum(seed_gap_counts)
            )
            output["still_falling_seed_count"] = int(
                np.sum(seed_still_falling)
            )

            output["replay_status"] = "ok"

        except Exception as exc:
            output["replay_status"] = (
                f"error: {type(exc).__name__}: {exc}"
            )

        output_rows.append(output)

        print(
            f"[{row_number + 1}/{len(test_events)}] "
            f"{event_row['event_id']} position={position} "
            f"{ctype}: {output['replay_status']}"
        )

    results = pd.DataFrame(output_rows)

    output_dir = resolve(
        "Results/models/baseline4_idm_ar1"
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    parquet_path = (
        Path(output_dir)
        / "baseline4_dhat_amendment3_test.parquet"
    )
    csv_path = (
        Path(output_dir)
        / "baseline4_dhat_amendment3_test.csv"
    )

    results.to_parquet(parquet_path, index=False)
    results.to_csv(csv_path, index=False)

    print("\nBaseline 4 Amendment 3 replay complete.")
    print(f"Test event-pair rows: {len(results)}")
    print(
        "Successful replays:",
        int(results["replay_status"].eq("ok").sum()),
    )
    print(
        "Failed replays:",
        int(results["replay_status"].ne("ok").sum()),
    )
    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_path}")

    print("\nReplay status by controller type:")
    print(
        results.groupby("controller_type")["replay_status"]
        .value_counts()
    )

    print("\nD-hat summary by controller type:")
    print(
        results.groupby("controller_type")["Dhat"]
        .agg(["count", "mean", "std", "min", "max"])
    )

    print("\nStill-falling simulation counts by controller type:")
    print(
        results.groupby("controller_type")[
            "still_falling_seed_count"
        ].sum()
    )

    return results


if __name__ == "__main__":
    run_baseline4_replay()
