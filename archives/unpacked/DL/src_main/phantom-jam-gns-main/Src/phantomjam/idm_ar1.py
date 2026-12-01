
"""Baseline 4: IDM with AR(1) acceleration noise.

Fits rho and sigma by Kalman likelihood, separately for each
controller type. IDM parameters are loaded from Baseline 3.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .idm import IDMParameters, idm_acceleration
from .config import load_config, resolve
from .splits import assign_split
from .training_data import prepare_all_datasets


DT = 0.1
OBSERVATION_NOISE = 0.02

# Initial search ranges used in the C1 diagnostic.
RHO_BOUNDS = (0.80, 0.99999)
SIGMA_BOUNDS = (0.03, 0.30)

CONTROLLER_TYPES = ["human", "ACC-min", "ACC-max"]


def get_idm_parameters(parameter_dict):
    """Convert saved Baseline 3 parameters into IDMParameters."""
    return IDMParameters(
        v0_mps=float(parameter_dict["v0_mps"]),
        T_s=float(parameter_dict["T_s"]),
        s0_m=float(parameter_dict["s0_m"]),
        a_mps2=float(parameter_dict["a_mps2"]),
        b_mps2=float(parameter_dict["b_mps2"]),
        delta=float(parameter_dict.get("delta", 4.0)),
    )


def prepare_chunks(train_df, dt=DT):
    """Create valid, time-ordered training chunks."""

    chunks = []

    group_columns = ["run_id", "chunk_id"]

    for _, group in train_df.groupby(group_columns, sort=False):
        group = group.sort_values("t").reset_index(drop=True)

        if len(group) < 2:
            continue

        times = group["t"].to_numpy(dtype=float)
        differences = np.diff(times)

        if not np.allclose(differences, dt, atol=0.02):
            continue

        required = ["gap", "v", "dv"]

        if group[required].isna().any().any():
            continue

        chunks.append({
            "gap": group["gap"].to_numpy(dtype=float),
            "v": group["v"].to_numpy(dtype=float),
            "dv": group["dv"].to_numpy(dtype=float),
        })

    if not chunks:
        raise ValueError("No valid training chunks found for Baseline 4.")

    return chunks


def kalman_log_likelihood(chunks, idm_params, rho, sigma, dt=DT):
    """Calculate total Kalman log-likelihood across training chunks.

    State:
        z_t = [v_t, xi_t]

    Transition:
        v_(t+1) = v_t + dt * (a_IDM,t + xi_t)
        xi_(t+1) = rho * xi_t + eta_t

    Observation:
        y_t = v_t + measurement_noise
    """

    if not (RHO_BOUNDS[0] <= rho <= RHO_BOUNDS[1]):
        return -np.inf

    if not (SIGMA_BOUNDS[0] <= sigma <= SIGMA_BOUNDS[1]):
        return -np.inf

    observation_variance = OBSERVATION_NOISE ** 2
    stationary_variance = sigma ** 2 / (1.0 - rho ** 2)

    total_ll = 0.0

    # State transition matrix.
    F = np.array([
        [1.0, dt],
        [0.0, rho],
    ])

    # Innovation enters the acceleration-noise state.
    Q = np.array([
        [0.0, 0.0],
        [0.0, sigma ** 2],
    ])

    H = np.array([1.0, 0.0])

    for chunk in chunks:
        speed = chunk["v"]
        gap = chunk["gap"]
        dv = chunk["dv"]

        # IDM drift evaluated at recorded states.
        drift = np.array([
            idm_acceleration(gap[i], speed[i], dv[i], idm_params)
            for i in range(len(speed))
        ])

        # Match the initialization used in the C1 diagnostic.
        mean = np.array([speed[0], 0.0])

        covariance = np.array([
            [1.0, 0.0],
            [0.0, stationary_variance],
        ])

        for t in range(len(speed)):
            # Measurement update.
            predicted_observation = H @ mean
            innovation = speed[t] - predicted_observation

            S = H @ covariance @ H.T + observation_variance

            if S <= 0 or not np.isfinite(S):
                return -np.inf

            total_ll += -0.5 * (
                np.log(2.0 * np.pi * S)
                + innovation ** 2 / S
            )

            K = covariance @ H / S

            mean = mean + K * innovation
            covariance = covariance - np.outer(K, H) @ covariance

            covariance = 0.5 * (covariance + covariance.T)

            # Predict the next state.
            control = np.array([dt * drift[t], 0.0])

            mean = F @ mean + control
            covariance = F @ covariance @ F.T + Q

    return float(total_ll)


def fit_ar1(chunks, idm_params):
    """Estimate rho and innovation SD sigma using Kalman likelihood."""

    def objective(parameters):
        rho, log_sigma = parameters
        sigma = np.exp(log_sigma)

        ll = kalman_log_likelihood(
            chunks=chunks,
            idm_params=idm_params,
            rho=rho,
            sigma=sigma,
        )

        if not np.isfinite(ll):
            return 1e100

        return -ll

    result = minimize(
        objective,
        x0=np.array([0.95, np.log(0.10)]),
        method="L-BFGS-B",
        bounds=[
            RHO_BOUNDS,
            (np.log(SIGMA_BOUNDS[0]), np.log(SIGMA_BOUNDS[1])),
        ],
    )

    rho = float(result.x[0])
    sigma = float(np.exp(result.x[1]))

    return {
        "rho": rho,
        "sigma": sigma,
        "observation_noise_mps": OBSERVATION_NOISE,
        "log_likelihood": float(-result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "rho_at_bound": bool(
            np.isclose(rho, RHO_BOUNDS[0], atol=1e-4)
            or np.isclose(rho, RHO_BOUNDS[1], atol=1e-4)
        ),
        "sigma_at_bound": bool(
            np.isclose(sigma, SIGMA_BOUNDS[0], atol=1e-4)
            or np.isclose(sigma, SIGMA_BOUNDS[1], atol=1e-4)
        ),
    }


def calibrate_all_ar1(datasets, idm_results, dt=DT):
    """Fit one AR(1) noise model per controller type."""

    results = {}

    for controller_type in CONTROLLER_TYPES:
        print(f"\nFitting Baseline 4 for {controller_type}...")

        train_df = datasets[controller_type].train

        idm_params = get_idm_parameters(
            idm_results[controller_type]["parameters"]
        )

        chunks = prepare_chunks(train_df, dt=dt)

        print(f"Training rows: {len(train_df)}")
        print(f"Valid training chunks: {len(chunks)}")

        result = fit_ar1(chunks, idm_params)

        results[controller_type] = {
            "controller_type": controller_type,
            "rho": result["rho"],
            "sigma": result["sigma"],
            "observation_noise_mps": OBSERVATION_NOISE,
            "log_likelihood": result["log_likelihood"],
            "success": result["success"],
            "message": result["message"],
            "rho_at_bound": result["rho_at_bound"],
            "sigma_at_bound": result["sigma_at_bound"],
            "n_training_chunks": len(chunks),
            "n_training_rows": len(train_df),
        }

        print(f"rho: {result['rho']:.5f}")
        print(f"sigma: {result['sigma']:.5f} m/s^2")
        print(f"Log-likelihood: {result['log_likelihood']:.3f}")
        print(f"Optimizer success: {result['success']}")
        print(
            "At bounds:",
            f"rho={result['rho_at_bound']},",
            f"sigma={result['sigma_at_bound']}",
        )

    return results


def main():
    data_config = load_config("Configs/data.toml")

    pairs_path = resolve(data_config["paths"]["pairs"])
    pairs = pd.read_parquet(pairs_path)

    split_config = load_config(
        "Configs/splits/by_run_time_blocks.toml"
    )

    split_labels = assign_split(pairs, split_config)
    datasets = prepare_all_datasets(pairs, split_labels)

    idm_path = resolve(
        "Results/models/baseline3_idm/idm_parameters.json"
    )

    with open(idm_path, "r") as f:
        idm_results = json.load(f)

    dt = float(data_config["sampling"]["dt"])

    results = calibrate_all_ar1(
        datasets=datasets,
        idm_results=idm_results,
        dt=dt,
    )

    output_dir = resolve("Results/models/baseline4_idm_ar1")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    output_path = Path(output_dir) / "ar1_parameters.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nBaseline 4 results saved to: {output_path}")


if __name__ == "__main__":
    main()
