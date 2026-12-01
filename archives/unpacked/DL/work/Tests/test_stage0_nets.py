import numpy as np
import pytest

from phantomjam.stage0.nets import MonotoneNet, SubhiSystem, softplus32


def _state(seed=0, mean=(30.0, 0.0, 15.0), std=(10.0, 1.0, 3.0), scale=0.5):
    r = np.random.default_rng(seed)
    return {"input_mean": np.array(mean, np.float32), "input_std": np.array(std, np.float32),
            "layer1.raw_weight": r.normal(0, scale, (64, 3)).astype(np.float32),
            "layer1.bias": r.normal(0, 0.1, 64).astype(np.float32),
            "layer2.raw_weight": r.normal(0, scale, (64, 64)).astype(np.float32),
            "layer2.bias": r.normal(0, 0.1, 64).astype(np.float32),
            "output_layer.raw_weight": r.normal(0, scale, (1, 64)).astype(np.float32),
            "output_layer.bias": r.normal(0, 0.1, 1).astype(np.float32)}


def test_softplus_stable_and_matches_reference():
    x = np.array([-100, -20, -1, 0, 1, 19.9, 20.1, 100, 1e4], np.float32)
    got = softplus32(x)
    assert np.isfinite(got).all()
    ref = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20).astype(np.float64))))
    np.testing.assert_allclose(got, ref, rtol=2e-6, atol=1e-30)
    assert (got >= 0).all()


def test_param_count_and_forward_matches_naive_loop():
    st = _state()
    net = MonotoneNet(st, dtype=np.float64)
    assert net.n_params == 4481
    x = np.array([[25.0, 0.5, 14.0], [10.0, -1.0, 20.0]])
    # naive per-row reference
    w = [np.log1p(np.exp(st[k].astype(np.float64))) for k in ("layer1.raw_weight", "layer2.raw_weight", "output_layer.raw_weight")]
    for row, out in zip(x, net(x)):
        z = (row - st["input_mean"]) / st["input_std"]
        z = np.array([z[0], z[1], -z[2]])
        h = np.tanh(w[0] @ z + st["layer1.bias"])
        h = np.tanh(w[1] @ h + st["layer2.bias"])
        assert out == pytest.approx(float((w[2] @ h)[0] + st["output_layer.bias"][0]), rel=1e-5)


def test_signs_jacobian_and_finite_difference():
    net = MonotoneNet(_state(1), dtype=np.float64)
    g = np.random.default_rng(2)
    x = np.stack([g.uniform(2, 80, 200), g.uniform(-5, 5, 200), g.uniform(0, 34, 200)], axis=1)
    j = net.jacobian(x)
    assert (j[:, 0] >= 0).all() and (j[:, 1] >= 0).all() and (j[:, 2] <= 0).all()
    for k in range(3):
        h = 1e-5 * net.std[k]
        up, dn = x.copy(), x.copy()
        up[:, k] += h
        dn[:, k] -= h
        np.testing.assert_allclose((net(up) - net(dn)) / (2 * h), j[:, k], rtol=1e-5, atol=1e-8)


def test_float32_forward_close_to_float64():
    st = _state(3)
    x = np.array([[40.0, 0.3, 12.0]] * 3)
    a32, a64 = MonotoneNet(st)(x.astype(np.float32)), MonotoneNet(st, dtype=np.float64)(x)
    np.testing.assert_allclose(a32, a64, rtol=1e-4, atol=1e-5)


def test_system_dispatch_by_controller():
    nets = {t: MonotoneNet(_state(i)) for i, t in enumerate(("human", "ACC-min", "ACC-max"))}
    sysm = SubhiSystem(nets)
    x = np.tile(np.array([[30.0, 0.0, 15.0]], np.float32), (3, 1))
    out = sysm(x, np.array([0, 1, 2]))
    for i, t in enumerate(("human", "ACC-min", "ACC-max")):
        assert out[i] == pytest.approx(float(nets[t](x[i:i + 1])[0]))
    assert np.isnan(sysm(x[:1], np.array([7]))[0])   # unknown index is NaN, never silently another net


def test_rejects_bad_shapes_and_std():
    st = _state()
    st["input_std"] = np.array([1.0, 0.0, 1.0], np.float32)
    with pytest.raises(ValueError):
        MonotoneNet(st)
    st = _state()
    st["layer1.raw_weight"] = st["layer1.raw_weight"][:32]
    with pytest.raises(ValueError):
        MonotoneNet(st)
