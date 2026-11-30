"""margin.py on synthetic data only: IDM reference cases from Checks (c3, c5) and autograd vs closed form."""
import numpy as np
import pytest
import torch

from phantomjam.idm import IDMParameters
from phantomjam.margin import (find_equilibrium_gap, idm_acceleration, idm_derivatives, margin,
                               peak_gain, readout, torch_derivatives)
from phantomjam.monotone_mlp import MonotoneAccelerationMLP

# One IDM (v0 30, T 1.0, s0 2, b 1.5, delta 4) at the equilibrium with gap ~5.45 m reproduces the derivative
# sets U and S of Checks/c3, c5 (U: a = 1.0; S: a = 2.5, same equilibrium, f_s and f_v scale with a, f_dv with sqrt(a)).
def idm(a):
    return IDMParameters(v0_mps=30.0, T_s=1.0, s0_m=2.0, a_mps2=a, b_mps2=1.5)


def equilibrium(p):
    v = 3.4544
    s_e = find_equilibrium_gap(lambda s, dv, vv: idm_acceleration(p, s, dv, vv), v, 3.0, 10.0)
    return s_e, v


def test_idm_unstable_case_margin_and_gain():
    p = idm(1.0)
    s_e, v = equilibrium(p)
    r = readout(idm_derivatives(p, s_e, 0.0, v), s_e)
    assert r["m"] == pytest.approx(-0.110, abs=5e-4)
    assert r["f_s"] == pytest.approx(0.3666, abs=1e-3)
    assert r["f_v"] == pytest.approx(-0.3668, abs=1e-3)
    assert r["f_dv"] == pytest.approx(0.5170, abs=1e-3)
    assert r["peak_gain"] == pytest.approx(1.0392, abs=5e-4)
    assert r["peak_freq_rad_s"] == pytest.approx(0.316, abs=2e-3)
    assert r["cutoff_rad_s"] == pytest.approx(0.468, abs=1e-3)
    assert not r["sign_constraint_active"]


def test_idm_stable_case_margin():
    p = idm(2.5)
    s_e, v = equilibrium(p)
    r = readout(idm_derivatives(p, s_e, 0.0, v), s_e)
    assert r["m"] == pytest.approx(0.254, abs=5e-4)
    assert np.isnan(r["peak_gain"])  # stable: no peak gain defined


def test_margin_from_derivative_sets_of_checks():
    assert margin(0.3666, -0.3668, 0.5170) == pytest.approx(-0.110, abs=5e-4)
    assert margin(0.9165, -0.9171, 0.8174) == pytest.approx(0.254, abs=5e-4)


def test_autograd_matches_closed_form_idm():
    p = idm(1.2)

    class TorchIDM(torch.nn.Module):
        def forward(self, x):
            s, dv, v = x[..., 0], x[..., 1], x[..., 2]
            sstar = p.s0_m + v * p.T_s - v * dv / (2 * (p.a_mps2 * p.b_mps2) ** 0.5)
            return p.a_mps2 * (1 - (v / p.v0_mps) ** p.delta - (sstar / s) ** 2)

    for s, dv, v in [(5.4, 0.0, 3.4), (20.0, 0.7, 15.0), (35.0, -1.0, 25.0)]:
        auto = torch_derivatives(TorchIDM(), s, dv, v)
        closed = idm_derivatives(p, s, dv, v)
        np.testing.assert_allclose(auto, closed, rtol=1e-9, atol=1e-12)


def test_no_equilibrium_in_band():
    p = idm(1.0)
    # at v = 15 the IDM equilibrium gap is about 17 m, outside a 3 to 8 m band
    assert find_equilibrium_gap(lambda s, dv, v: idm_acceleration(p, s, dv, v), 15.0, 3.0, 8.0) is None


def test_monotone_network_derivative_signs_and_active_flag():
    torch.manual_seed(0)
    model = MonotoneAccelerationMLP([20.0, 0.0, 15.0], [10.0, 5.0, 5.0]).double()
    for s, dv, v in [(10.0, 0.0, 15.0), (30.0, 2.0, 5.0), (5.0, -3.0, 25.0)]:
        f_s, f_v, f_dv = torch_derivatives(model, s, dv, v)
        assert f_s >= 0 and f_dv >= 0 and f_v <= 0
    r = readout((0.0, -0.3, 0.5), 10.0)
    assert r["sign_constraint_active"] and r["active_terms"] == "f_s"
