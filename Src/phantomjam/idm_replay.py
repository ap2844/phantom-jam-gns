
"""Baseline 3: deterministic IDM event-level replay using Amendment 3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve
from .idm import IDMParameters, idm_acceleration


DT = 0.1
CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]


def load_idm_parameters():
    path = resolve("Results/models/baseline3_idm/idm_parameters.json")

    with open(path) as f:
        results = json.load(f)

    return {
        ctype: IDMParameters(**results[ctype]["parameters"])
        for ctype in CONTROLLER_TYPES
    }


def find_time_index(times, target):
    if not np.isfinite(target):
        raise ValueError(f"Invalid requested time: {target}")

    idx = int(np.argmin(np.abs(times - float(target))))

    if not np.isclose(times[idx], float(target), atol=1e-5):
        raise ValueError(
            f"Time {target} is not on the pair-table time grid. "
            f"Nearest time is {times[idx]}."
        )

    return idx


def simulate_pair(pair, window_start, t_fall, search_end, idm_params, accel_fn=None):
    """Deterministic simulation against the recorded leader trajectory.

    By default the follower is an IDM (idm_params). accel_fn(gap, speed, dv) -> float, if given,
    replaces it (used by mlp_replay); window, integrator and clipping are then identical.
    """

    pair = pair.sort_values("t").reset_index(drop=True)

    times = pair["t"].to_numpy(dtype=float)
    recorded_v = pair["v"].to_numpy(dtype=float)
    recorded_gap = pair["gap"].to_numpy(dtype=float)
    leader_x = pair["x_lead"].to_numpy(dtype=float)
    leader_v = pair["v_lead"].to_numpy(dtype=float)

    start_idx = find_time_index(times, window_start)
    fall_idx = find_time_index(times, t_fall)
    end_idx = find_time_index(times, search_end)

    if not start_idx < fall_idx <= end_idx:
        raise ValueError(
            "Expected window_start < t_fall <= foll_search_end."
        )

    if not np.isfinite(recorded_v[start_idx]):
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

    simulated_v[0] = max(float(recorded_v[start_idx]), 0.0)
    simulated_gap[0] = float(recorded_gap[start_idx])

    nonpositive_gaps = int(simulated_gap[0] <= 0.0)

    for j in range(n - 1):
        i = start_idx + j

        speed = simulated_v[j]
        gap = simulated_gap[j]

        # Pair-table convention: leader speed minus follower speed.
        dv = leader_v[i] - speed

        if accel_fn is None:
            acceleration = idm_acceleration(
                gap=gap,
                speed=speed,
                dv=dv,
                params=idm_params,
            )
        else:
            acceleration = float(accel_fn(gap, speed, dv))

        # Semi-implicit Euler update.
        next_speed = max(0.0, speed + acceleration * DT)

        leader_displacement = leader_x[i + 1] - leader_x[i]
        next_gap = gap + leader_displacement - next_speed * DT

        simulated_v[j + 1] = next_speed
        simulated_gap[j + 1] = next_gap

        if next_gap <= 0.0:
            nonpositive_gaps += 1

    fall_local = fall_idx - start_idx
    end_local = end_idx - start_idx

    # Amendment 3: inclusive search interval, retaining the minimum
    # even if the simulated follower is still falling at the boundary.
    simulated_search = simulated_v[fall_local:end_local + 1]

    if len(simulated_search) == 0:
        raise ValueError("Empty simulated follower search interval.")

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


def replay_event_pair(pair, event_row, idm_params, accel_fn=None):
    result = simulate_pair(
        pair=pair,
        window_start=event_row["window_start"],
        t_fall=event_row["t_fall"],
        search_end=event_row["foll_search_end"],
        idm_params=idm_params,
        accel_fn=accel_fn,
    )

    follower_start = float(event_row["foll_start"])
    leader_depth = float(event_row["lead_depth"])

    if (
        not np.isfinite(follower_start)
        or not np.isfinite(leader_depth)
        or leader_depth <= 0.0
    ):
        return np.nan, result

    simulated_depth = (
        follower_start - result["simulated_min_speed"]
    )

    dhat = simulated_depth / leader_depth

    return float(dhat), result


def run_baseline3_replay():
    pairs = pd.read_parquet(
        resolve("Data/processed/astazero/pairs.parquet")
    )
    events = pd.read_parquet(
        resolve("Data/processed/astazero/events_v4.parquet")
    )

    test_events = events.loc[
        events["split"].eq("test")
    ].copy()

    if len(test_events) != 84:
        raise ValueError(
            f"Expected 84 Amendment 3 test event-pairs, "
            f"but found {len(test_events)}."
        )

    models = load_idm_parameters()

    pair_groups = {
        key: group.copy()
        for key, group in pairs.groupby(
            ["run_id", "file", "position", "controller_type"],
            sort=False,
        )
    }

    output_rows = []

    for row_number, (_, event_row) in enumerate(test_events.iterrows()):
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
            "nonpositive_gap_count": np.nan,
            "still_falling_at_boundary": False,
            "replay_status": "not_started",
        }

        try:
            key = (run_id, file_name, position, ctype)

            if key not in pair_groups:
                raise KeyError(f"No pair-table trajectory found for {key}.")

            if ctype not in models:
                raise KeyError(f"No fitted IDM model found for {ctype}.")

            dhat, simulation = replay_event_pair(
                pair=pair_groups[key],
                event_row=event_row,
                idm_params=models[ctype],
            )

            output["Dhat"] = dhat
            output["nonpositive_gap_count"] = (
                simulation["nonpositive_gaps"]
            )
            output["still_falling_at_boundary"] = (
                simulation["still_falling_at_boundary"]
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

    output_dir = resolve("Results/models/baseline3_idm")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    parquet_path = (
        Path(output_dir) / "baseline3_dhat_amendment3_test.parquet"
    )
    csv_path = (
        Path(output_dir) / "baseline3_dhat_amendment3_test.csv"
    )

    results.to_parquet(parquet_path, index=False)
    results.to_csv(csv_path, index=False)

    print("\nBaseline 3 Amendment 3 replay complete.")
    print("Test event-pair rows:", len(results))
    print(
        "Successful replays:",
        int(results["replay_status"].eq("ok").sum()),
    )
    print(
        "Failed replays:",
        int(results["replay_status"].ne("ok").sum()),
    )
    print("Saved:", parquet_path)
    print("Saved:", csv_path)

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

    print("\nNonpositive gap counts by controller type:")
    print(
        results.groupby("controller_type")["nonpositive_gap_count"]
        .sum()
    )

    return results
