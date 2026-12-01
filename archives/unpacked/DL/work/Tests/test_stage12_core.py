"""Stage 12 unit tests (synthetic only): causal SG filter, E2 simulator / arms / analytic identity / MLP gradients / margins."""
import numpy as np

import phantomjam.stage0  # noqa: F401
from phantomjam.stage12 import causal as C
from phantomjam.stage12 import synth as S


def test_causal_sg_reproduces_quadratic_and_is_causal():
    t = np.arange(60) * 0.1
    v = 3 + 2 * t - 0.5 * t ** 2
    a = C.causal_sg(v)
    assert np.allclose(a[10:], 2 - t[10:], atol=1e-9)           # exact for polynomials of order <= 2
    assert np.allclose(a[2:10], 2 - t[2:10], atol=1e-9)         # expanding window also exact
    v2 = v.copy()
    v2[30:] += np.random.default_rng(0).normal(size=30)         # changing the future must not change the past
    assert np.allclose(C.causal_sg(v2)[:30], a[:30])
    assert np.allclose(C.centred_sg(v)[10:-10], (2 - t)[10:-10], atol=1e-9)


def test_causal_lags_centred_on_a_ramp_of_acceleration():
    t = np.arange(200) * 0.1
    v = 10 + np.sin(t)
    ac, ace = C.causal_sg(v), C.centred_sg(v)
    # causal estimate is the centred one delayed by ~ 0.5 s: its error vs the true derivative is larger
    true = np.cos(t)
    assert np.abs(ac - true)[20:-20].mean() > np.abs(ace - true)[20:-20].mean()


def test_law_margin_and_equilibrium():
    for m in S.REGIMES.values():
        law = S.law_from_margin(m)
        assert abs(law["margin"] - m) < 1e-12
        f = S.law_fn(law)
        assert abs(f(np.array([[S.eq_gap(law, 12.0), 0.0, 12.0]]))[0]) < 1e-9


def test_simulation_and_clean_fit_recovers_truth():
    law = S.law_from_margin(0.12)
    X, a, n = S.simulate(S.law_fn(law), law, 6, 60.0, np.random.default_rng(0), a_noise=0.0)
    c = S.fit_linear(X, a)
    assert n == 6 and abs(c["f_s"] - law["f_s"]) < 1e-6 and abs(c["f_dv"] - 0.6) < 1e-6 and abs(c["f_v"] + 0.3) < 1e-6


def test_arms_conventions_and_analytic_identity():
    law = S.law_from_margin(-0.005)
    X, a, _ = S.simulate(S.law_fn(law), law, 6, 60.0, np.random.default_rng(1))
    sd = X[:, 2].std()
    Xp, yp, d = S.make_arm(X, a, "plain", 0.05, sd, 3)
    assert np.allclose(Xp[:, 2] - X[:, 2], d) and np.allclose(Xp[:, 1] - X[:, 1], -d) and np.allclose(yp, a, atol=1e-5)
    Xc, yc, d2 = S.make_arm(X, a, "corrected", 0.05, sd, 3)
    assert np.allclose(d, d2) and np.allclose(yc, a - d / S.DT, atol=1e-4)           # same noise in every arm
    _, ys, _ = S.make_arm(X, a, "sham", 0.05, sd, 3)
    assert not np.allclose(ys, yp) and abs(np.corrcoef(ys - a, d)[0, 1]) < 0.1        # independent of d
    wp, wc = S.fit_linear(Xp, yp), S.fit_linear(Xp, yc)
    emp = np.array([wc[k] - wp[k] for k in ("f_s", "f_dv", "f_v")])
    assert np.abs(emp - S.analytic_shift(Xp, d, S.DT, 1.0)).max() < 1e-6
    _, yh, _ = S.make_arm(X, a, "partial", 0.05, sd, 3)
    wh = S.fit_linear(Xp, yh)
    assert np.abs(np.array([wh[k] - wp[k] for k in ("f_s", "f_dv", "f_v")]) - S.analytic_shift(Xp, d, S.DT, 0.5)).max() < 1e-6


def test_mlp_jacobian_matches_finite_difference_and_learns_linear_law():
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(5, 60, 3000), rng.normal(0, 2, 3000), rng.uniform(5, 25, 3000)]
    net = S.MLP(X.mean(0), X.std(0), 0)
    x = X[:5]
    J = net.jac(x)
    for k in range(3):
        h = np.zeros(3)
        h[k] = 1e-5
        assert np.allclose(J[:, k], (net(x + h) - net(x - h)) / 2e-5, atol=1e-6)
    y = 0.1 * (X[:, 0] - 5) + 0.6 * X[:, 1] - 0.3 * X[:, 2]
    net.train(X, y, steps=1500, seed=0)
    assert np.mean((net(X) - y) ** 2) < 0.05 * np.var(y)


def test_amplification_stable_below_unstable():
    st, un = S.law_from_margin(0.12), S.law_from_margin(-0.04)
    a_s = S.amplification(S.law_fn(st), 15.0, S.eq_gap(st, 15.0))
    a_u = S.amplification(S.law_fn(un), 15.0, S.eq_gap(un, 15.0))
    assert a_s < 1.0 < a_u * 1.5 and a_s < a_u
