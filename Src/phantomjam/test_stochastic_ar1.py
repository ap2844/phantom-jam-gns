import numpy as np

from phantomjam.stochastic_ar1 import (
    AR1Params,
    fit_ar1_kalman,
    kalman_loglikelihood,
    sample_ar1_noise,
    stochastic_acceleration,
)


def test_ar1_sampler_is_finite_and_reproducible():
    p = AR1Params(rho=0.97, sigma_eta=0.03)

    a = sample_ar1_noise(100, p, np.random.default_rng(7))
    b = sample_ar1_noise(100, p, np.random.default_rng(7))

    assert np.all(np.isfinite(a))
    assert np.allclose(a, b)


def test_kalman_likelihood_is_finite():
    rng = np.random.default_rng(11)
    p = AR1Params(rho=0.97, sigma_eta=0.02)

    eps = sample_ar1_noise(300, p, rng)
    a = np.zeros(299)
    v = np.zeros(300)

    for t in range(299):
        v[t + 1] = v[t] + 0.1 * (a[t] + eps[t])

    v += rng.normal(0.0, 0.02, size=len(v))

    ll = kalman_loglikelihood(
        [{"v": v, "a_drift": a}],
        0.97,
        0.02,
    )

    assert np.isfinite(ll)


def test_fit_returns_valid_parameters():
    rng = np.random.default_rng(21)
    chunks = []

    for _ in range(4):
        p = AR1Params(rho=0.975, sigma_eta=0.025)
        eps = sample_ar1_noise(250, p, rng)

        a = np.zeros(249)
        v = np.zeros(250)

        for t in range(249):
            v[t + 1] = v[t] + 0.1 * eps[t]

        v += rng.normal(0.0, 0.02, size=len(v))

        chunks.append({"v": v, "a_drift": a})

    fit = fit_ar1_kalman(chunks)

    assert 0.94 <= fit.rho <= 0.998
    assert fit.sigma_eta > 0


def test_acceleration_addition():
    assert np.isclose(stochastic_acceleration(0.4, -0.1), 0.3)
