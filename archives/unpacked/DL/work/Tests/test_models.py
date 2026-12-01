"""Independent physical-unit checks; synthetic inputs, never project test data."""
import pytest
import torch

from phantomjam.models import (
    MonotonicDrift, corrupt_inputs, margin, random_walk_noise, semi_implicit,
)


def test_derivatives_obey_all_three_physical_signs():
    torch.manual_seed(4)
    model = MonotonicDrift(mean=[30., 0., 20.], scale=[15., 2., 7.], hidden=32)
    x = torch.rand(128, 3) * torch.tensor([100., 10., 35.])
    x[:, 1] -= 5
    x.requires_grad_(True)
    types = torch.arange(len(x)) % 3
    a = model(x, types)
    d = torch.autograd.grad(a.sum(), x)[0]
    assert torch.isfinite(a).all() and torch.isfinite(d).all()
    assert (d[:, 0] >= -1e-7).all()
    assert (d[:, 1] >= -1e-7).all()
    assert (d[:, 2] <= 1e-7).all()
    # A saturated all-zero derivative network would pass signs but be unusable.
    assert d.abs().sum() > 1e-5


def test_autograd_derivatives_include_normalisation_scale():
    torch.manual_seed(7)
    model = MonotonicDrift(mean=[30., 0., 20.], scale=[20., 4., 10.], hidden=16).double()
    x = torch.tensor([[32., .4, 19.]], dtype=torch.float64, requires_grad=True)
    types = torch.zeros(1, dtype=torch.long)
    exact = torch.autograd.grad(model(x, types).sum(), x)[0]
    eps = 1e-4
    for j in range(3):
        step = torch.zeros_like(x)
        step[:, j] = eps
        finite = (model(x + step, types) - model(x - step, types)) / (2 * eps)
        assert finite.item() == pytest.approx(exact[0, j].item(), rel=2e-4, abs=1e-8)


class LinearReference(torch.nn.Module):
    def __init__(self, fs, fv, fdv):
        super().__init__()
        self.register_buffer('coef', torch.tensor([fs, fdv, fv], dtype=torch.float64))

    def forward(self, x, types=None):
        return (x * self.coef).sum(dim=-1)


@pytest.mark.parametrize('slopes,expected', [
    ((.3666, -.3668, .5170), -.110),
    ((.9165, -.9171, .8174), .254),
])
def test_c2_known_answer_stability_margin(slopes, expected):
    # These are linear reference slopes in Checks/c2_noise_injection.py, not IDM.
    model = LinearReference(*slopes)
    x = torch.tensor([[30., 0., 20.]], dtype=torch.float64)
    m = margin(model, x, torch.zeros(1, dtype=torch.long))
    assert torch.as_tensor(m).item() == pytest.approx(expected, abs=5e-4)


def test_semi_implicit_euler_uses_new_follower_and_leader_speeds():
    s, v = semi_implicit(torch.tensor(20.), torch.tensor(10.), torch.tensor(12.), torch.tensor(2.))
    assert v.item() == pytest.approx(10.2)
    assert s.item() == pytest.approx(20.18, abs=2e-6)


def test_speed_floor_allows_no_reverse_and_does_not_clip_gap():
    s, v = semi_implicit(torch.tensor(.01), torch.tensor(1.), torch.tensor(0.), torch.tensor(-20.))
    assert v.item() == 0.
    assert s.item() == pytest.approx(.01)
    s, v = semi_implicit(torch.tensor(.01), torch.tensor(1.), torch.tensor(0.), torch.tensor(0.))
    assert s.item() < 0.  # Collisions must remain observable rather than being repaired.


@pytest.mark.parametrize('alpha', [0., .5, 1.])
def test_noise_target_correction_and_all_corrupted_feature_signs(alpha):
    x = torch.tensor([[20., 1., 15.]])
    target = torch.tensor([.4])
    # delta = follower velocity, leader velocity, follower position, leader position.
    delta = torch.tensor([[.2, -.1, .03, -.02]])
    xn, yn = corrupt_inputs(x, target, delta, alpha)
    torch.testing.assert_close(xn, torch.tensor([[19.95, .7, 15.2]]))
    torch.testing.assert_close(yn, torch.tensor([.4 - 2. * alpha]))
    torch.testing.assert_close(x, torch.tensor([[20., 1., 15.]]))
    torch.testing.assert_close(target, torch.tensor([.4]))


def test_five_step_random_walk_has_registered_final_velocity_sd_and_position_covariance():
    generator = torch.Generator().manual_seed(83)
    eta = .2
    delta = random_walk_noise(100_000, eta, 'cpu', generator=generator)
    vf, vl, pf, pl = delta.double().unbind(-1)
    # Five independent velocity increments eta/sqrt(5); position integrates all five.
    assert vf.std().item() == pytest.approx(eta, rel=.015)
    assert vl.std().item() == pytest.approx(eta, rel=.015)
    expected_position_variance = .1**2 * eta**2 / 5 * sum(j*j for j in range(1, 6))
    assert pf.var().item() == pytest.approx(expected_position_variance, rel=.02)
    assert pl.var().item() == pytest.approx(expected_position_variance, rel=.02)
    assert (vf*pf).mean().item() == pytest.approx(.1*eta**2*3, rel=.02)
    assert abs((vf*vl).mean().item()) < .001
