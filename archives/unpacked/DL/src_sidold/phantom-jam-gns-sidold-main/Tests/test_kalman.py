"""Known-answer likelihood checks independent of the filter implementation."""
import numpy as np
import pytest

from phantomjam.kalman import kalman_nll


def dense_conditional_nll(y, acceleration, rho, sigma, obs_sd=.02, dt=.1):
    """Dense Gaussian for v_t = v_0 + dt*sum_{k<t}(a_k+xi_k).

    sigma is stationary SD. Initial speed is conditioned on its observation:
    mean y0, uncertainty obs_sd²; all later observations retain obs_sd² noise.
    """
    n = len(y)
    cov_xi = sigma**2 * rho**np.abs(np.subtract.outer(np.arange(n-1), np.arange(n-1)))
    summation = np.tril(np.ones((n-1, n-1))) * dt
    cov = summation @ cov_xi @ summation.T
    cov += obs_sd**2 * (np.eye(n-1) + np.ones((n-1, n-1)))
    mean = y[0] + dt*np.cumsum(acceleration[:n-1])
    residual = y[1:] - mean
    return .5 * ((n-1)*np.log(2*np.pi) + np.linalg.slogdet(cov)[1]
                 + residual @ np.linalg.solve(cov, residual))


@pytest.mark.parametrize('rho,sigma', [(0., .3), (.95, .3), (.998, .05)])
def test_filter_matches_dense_gaussian_likelihood(rho, sigma):
    y = np.array([10., 10.02, 10.011, 10.03, 10.015, 10.04])
    a = np.array([.03, .01, -.02, .01, .02, 0.])
    observed = float(kalman_nll(y, a, rho, sigma))
    expected = dense_conditional_nll(y, a, rho, sigma)
    assert observed == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_stationary_sigma_and_innovation_sigma_are_not_interchangeable():
    rho, stationary = .95, .3
    innovation = stationary*np.sqrt(1-rho**2)
    assert innovation == pytest.approx(.093674969976, rel=1e-9)
    y = np.array([20., 20.04, 20.08, 20.12, 20.16])
    a = np.zeros(len(y))
    assert float(kalman_nll(y, a, rho, stationary)) != pytest.approx(float(kalman_nll(y, a, rho, innovation)))


@pytest.mark.parametrize('rho,sigma', [(1., .1), (-1., .1), (.95, -.1), (.95, 0.)])
def test_invalid_ar1_parameters_rejected(rho, sigma):
    try:
        result = float(kalman_nll(np.array([1., 1.01, 1.02]), np.zeros(3), rho, sigma))
    except ValueError:
        return
    assert not np.isfinite(result), 'Invalid stationary AR(1) must not receive finite likelihood'
