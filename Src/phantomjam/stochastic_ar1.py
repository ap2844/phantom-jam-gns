"""AR(1) acceleration-noise extension for the Phantom Jam drift model.

The deterministic drift model remains unchanged:
    a_t = f_theta(gap_t, dv_t, v_t)

The stochastic replay adds a controller-specific AR(1) residual:
    eps_{t+1} = rho * eps_t + eta_t
    eta_t ~ Normal(0, sigma_eta**2)
    a_t = f_theta(...) + eps_t

Fit parameters using TRAINING chunks only. Each chunk is a dict with:
    v: observed follower speeds, shape [T]
    a_drift: deterministic drift predictions evaluated at recorded states,
             shape [T-1] (or [T], in which case the final value is ignored)

The Kalman state is [latent_speed, eps]. Speed observations have fixed
standard deviation 0.02 m/s, matching Configs/baselines.toml.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class AR1Params:
    rho: float
    sigma_eta: float
    observation_noise_mps: float = 0.02

    def __post_init__(self):
        if not (0.0 < self.rho < 1.0):
            raise ValueError("rho must be between 0 and 1")
        if not (self.sigma_eta > 0.0):
            raise ValueError("sigma_eta must be positive")
        if not (self.observation_noise_mps > 0.0):
            raise ValueError("observation noise must be positive")


def _validate_chunk(chunk: Mapping, dt: float):
    if "v" not in chunk or "a_drift" not in chunk:
        raise KeyError("each chunk must contain 'v' and 'a_drift'")

    v = np.asarray(chunk["v"], dtype=np.float64).reshape(-1)
    a = np.asarray(chunk["a_drift"], dtype=np.float64).reshape(-1)

    if len(v) < 3:
        raise ValueError("each chunk must contain at least 3 speed samples")
    if len(a) == len(v):
        a = a[:-1]
    if len(a) != len(v) - 1:
        raise ValueError("a_drift must have length len(v)-1 or len(v)")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(a)):
        raise ValueError("chunk contains non-finite values")
    if dt <= 0:
        raise ValueError("dt must be positive")

    return v, a


def kalman_loglikelihood(
    chunks: Iterable[Mapping],
    rho: float,
    sigma_eta: float,
    dt: float = 0.1,
    observation_noise_mps: float = 0.02,
) -> float:
    """Return summed Gaussian innovation log-likelihood over independent chunks."""
    if not (0.0 < rho < 1.0) or sigma_eta <= 0:
        return -np.inf

    r_obs = observation_noise_mps ** 2
    total = 0.0
    n_obs = 0

    for chunk in chunks:
        v_obs, a_drift = _validate_chunk(chunk, dt)

        # State z_t = [latent follower speed, AR(1) acceleration residual].
        F = np.array([[1.0, dt], [0.0, rho]], dtype=np.float64)
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        Q = np.array([
            [0.0, 0.0],
            [0.0, sigma_eta ** 2]
        ], dtype=np.float64)
        R = r_obs

        # The first measured speed initializes latent speed. The AR(1)
        # residual starts in its stationary distribution.
        z = np.array([v_obs[0], 0.0], dtype=np.float64)
        P = np.diag([
            r_obs,
            sigma_eta ** 2 / (1.0 - rho ** 2)
        ])

        for k in range(len(a_drift)):
            # Known deterministic acceleration is an input to the speed state.
            z = F @ z + np.array([dt * a_drift[k], 0.0])
            P = F @ P @ F.T + Q

            innovation = float(v_obs[k + 1] - (H @ z)[0])
            S = float((H @ P @ H.T)[0, 0] + R)

            if not np.isfinite(S) or S <= 0:
                return -np.inf

            total += -0.5 * (
                np.log(2.0 * np.pi * S) + innovation ** 2 / S
            )
            n_obs += 1

            K = (P @ H.T)[:, 0] / S
            z = z + K * innovation

            # Joseph form is numerically safer than (I-KH)P.
            I_KH = np.eye(2) - np.outer(K, H[0])
            P = I_KH @ P @ I_KH.T + np.outer(K, K) * R
            P = 0.5 * (P + P.T)

    if n_obs == 0:
        raise ValueError("no observations available for AR(1) fitting")

    return float(total)


def fit_ar1_kalman(
    chunks: Iterable[Mapping],
    dt: float = 0.1,
    observation_noise_mps: float = 0.02,
    rho_bounds: tuple[float, float] = (0.94, 0.998),
    sigma_bounds: tuple[float, float] = (1e-4, 5.0),
) -> AR1Params:
    """Maximum-likelihood fit of rho and innovation scale on supplied chunks."""
    chunks = list(chunks)

    if not chunks:
        raise ValueError("at least one training chunk is required")

    for chunk in chunks:
        _validate_chunk(chunk, dt)

    rlo, rhi = rho_bounds
    slo, shi = sigma_bounds

    if not (0 < rlo < rhi < 1 and 0 < slo < shi):
        raise ValueError("invalid parameter bounds")

    def objective(theta):
        rho = float(theta[0])
        sigma = float(np.exp(theta[1]))

        ll = kalman_loglikelihood(
            chunks,
            rho,
            sigma,
            dt=dt,
            observation_noise_mps=observation_noise_mps,
        )

        return 1e100 if not np.isfinite(ll) else -ll

    # Several deterministic starting points reduce sensitivity to a poor start.
    starts = [
        (0.97, np.log(0.02)),
        (0.985, np.log(0.05)),
        (0.995, np.log(0.10)),
    ]

    fits = []

    for rho0, log_s0 in starts:
        result = minimize(
            objective,
            x0=np.array([rho0, log_s0]),
            method="L-BFGS-B",
            bounds=[
                (rlo, rhi),
                (np.log(slo), np.log(shi)),
            ],
        )

        if result.success and np.isfinite(result.fun):
            fits.append(result)

    if not fits:
        raise RuntimeError("AR(1) Kalman likelihood optimization failed")

    best = min(fits, key=lambda x: x.fun)

    return AR1Params(
        rho=float(best.x[0]),
        sigma_eta=float(np.exp(best.x[1])),
        observation_noise_mps=float(observation_noise_mps),
    )


def sample_ar1_noise(
    n_steps: int,
    params: AR1Params,
    rng: np.random.Generator,
    initial: float | None = None,
) -> np.ndarray:
    """Sample a stationary AR(1) acceleration residual sequence."""
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if n_steps == 0:
        return np.empty(0, dtype=np.float64)

    stationary_sd = params.sigma_eta / np.sqrt(1.0 - params.rho ** 2)

    eps = np.empty(n_steps, dtype=np.float64)
    eps[0] = (
        rng.normal(0.0, stationary_sd)
        if initial is None
        else float(initial)
    )

    innovations = rng.normal(
        0.0,
        params.sigma_eta,
        size=max(0, n_steps - 1),
    )

    for t in range(1, n_steps):
        eps[t] = params.rho * eps[t - 1] + innovations[t - 1]

    return eps


def stochastic_acceleration(
    drift_acceleration: float,
    epsilon_t: float,
) -> float:
    """Combine deterministic drift and the current AR(1) residual."""
    return float(drift_acceleration + epsilon_t)
