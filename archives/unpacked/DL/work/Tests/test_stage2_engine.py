"""Stage 2 engine tests: float64 finite-difference gradients (lag incl. gamma, history), memoryless-limit
equivalence, no-future-leak, data helpers, determinism, equivalence of the stage2 mlp path with Stage 1."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

import phantomjam.stage0  # noqa: E402,F401
from phantomjam.stage1.losses import acc_loss as acc1, rollout_loss as roll1  # noqa: E402
from phantomjam.stage1.nets import AccNet, KEYS  # noqa: E402
from phantomjam.stage2 import data as D2  # noqa: E402
from phantomjam.stage2.nets import HistModel, LagModel, MLPModel  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "stage2"
GC_LOG = {}
MEAN, STD = [20.0, 0.0, 12.0], [5.0, 1.0, 3.0]
LSTD = np.array([0.5, 1.0, 0.3])


def _perturb(model, p, seed):
    r = np.random.default_rng(seed + 100)
    for k in ("W1", "W2", "W3"):
        fan = p[k].shape[1]
        p[k] = r.uniform(-1, 1, p[k].shape) / np.sqrt(fan) * 1.5
    for k in ("b1", "b2", "b3"):
        p[k] = r.normal(0, 0.3, p[k].shape)
    return p


def _lag(variant="unconstrained", seed=0, rho=-0.4, lag_init="prev"):
    m = LagModel(variant, MEAN, STD, np.float64, tau0=0.3, lag_init=lag_init)
    p = m.init_params(seed)
    if variant == "monotone":
        r = np.random.default_rng(seed + 100)
        for k in ("W1", "W2", "W3"):
            p[k] = np.log(np.expm1(r.uniform(0.05, 1.0, p[k].shape) / np.sqrt(p[k].shape[1])))
        for k in ("b1", "b2", "b3"):
            p[k] = r.normal(0, 0.3, p[k].shape)
    else:
        _perturb(m, p, seed)
    p["rho"] = np.array([rho])
    return m, p


def _hist(L=4, hidden=8, seed=0):
    m = HistModel(MEAN, STD, np.float64, L=L, hidden=hidden)
    p = _perturb(m, m.init_params(seed), seed)
    return m, p


def _traj(n, T, seed=1):
    rng = np.random.default_rng(seed)
    vl = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    xl = 100 + np.cumsum(vl * 0.1, 0)
    v = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    x = 80 + np.cumsum(v * 0.1, 0) + rng.normal(0, 0.5, (1, n))
    a = rng.normal(0, 0.5, (T, n))
    return np.stack([x, v, xl, vl, a]).astype(np.float64)


def _fd_check(name, model, params, loss_fn, grad_fn, n_coord=150, eps=1e-5, seed=5):
    g = grad_fn(params)
    rng = np.random.default_rng(seed)
    coords = {k: (np.arange(params[k].size) if params[k].size <= n_coord else rng.choice(params[k].size, n_coord, replace=False))
              for k in params}
    errs, ag, af = {}, [], []
    for k in params:
        flat, fd = params[k].reshape(-1), []
        for i in coords[k]:
            old = flat[i]
            flat[i] = old + eps
            lp = loss_fn(params)
            flat[i] = old - eps
            lm = loss_fn(params)
            flat[i] = old
            fd.append((lp - lm) / (2 * eps))
        a, b = g[k].reshape(-1)[coords[k]], np.array(fd)
        errs[k] = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-300))
        ag.append(a)
        af.append(b)
    ag, af = np.concatenate(ag), np.concatenate(af)
    overall = float(np.linalg.norm(ag - af) / (np.linalg.norm(ag) + np.linalg.norm(af)))
    GC_LOG[name] = {"overall_rel_err": overall, "per_tensor": errs, "grad_norm": float(np.linalg.norm(ag))}
    assert np.linalg.norm(ag) > 1e-6, name
    assert overall < 1e-5, (name, errs)
    assert max(errs.values()) < 1e-5, (name, errs)


def _acc_closures(model, which):
    rng = np.random.default_rng(9)
    n = 40
    X = np.stack([rng.normal(20, 5, n), rng.normal(0, 1, n), rng.normal(12, 3, n)], 1)
    y = rng.normal(0, 1, n)
    if which == "lag":
        batch = (X, y, rng.normal(0, 1, n))
    else:
        batch = (np.stack([rng.normal(20, 5, (n, model.L)), rng.normal(0, 1, (n, model.L)),
                           rng.normal(12, 3, (n, model.L))], 2), y)

    def loss(p):
        return model.acc_loss(model.effective(p), batch)

    def grad(p):
        g = model.zeros_like_params()
        model.acc_loss(model.effective(p), batch, g)
        return model.param_grads(p, g)
    return loss, grad


def _roll_closures(model, horizon=12, warmup=4):
    seg = _traj(6, model.prehist + horizon + 1)
    saved = model.std.copy() if hasattr(model, "std") else None
    # loss scales (small -> larger, well-conditioned loss) as in the Stage 1 tests
    model.std = LSTD.copy()
    if hasattr(model, "net"):
        model.net.std = LSTD.copy()

    def loss(p):
        return model.rollout_loss(model.effective(p), seg, 0.1, horizon, warmup)

    def grad(p):
        g = model.zeros_like_params()
        model.rollout_loss(model.effective(p), seg, 0.1, horizon, warmup, g)
        return model.param_grads(p, g)
    return loss, grad, saved


@pytest.mark.parametrize("variant", ["unconstrained", "monotone"])
@pytest.mark.parametrize("lag_init", ["prev", "first"])
def test_gradcheck_lag_acc_and_rollout(variant, lag_init):
    m, p = _lag(variant, lag_init=lag_init)
    loss, grad = _acc_closures(m, "lag")
    _fd_check(f"lag-{variant}-{lag_init}/acc", m, p, loss, grad)
    m, p = _lag(variant, lag_init=lag_init)
    loss, grad, _ = _roll_closures(m)
    _fd_check(f"lag-{variant}-{lag_init}/rollout", m, p, loss, grad, n_coord=120)
    assert abs(grad(p)["rho"][0]) > 1e-8                    # gamma actually receives gradient


def test_gradcheck_lag_gamma_extremes_and_clamp():
    for rho in (-3.0, 2.0):
        m, p = _lag("unconstrained", rho=rho)
        loss, grad, _ = _roll_closures(m)
        _fd_check(f"lag-rho{rho}/rollout", m, p, loss, grad, n_coord=60)


@pytest.mark.parametrize("L", [1, 3, 5])
def test_gradcheck_hist(L):
    m, p = _hist(L=L)
    loss, grad = _acc_closures(m, "hist")
    _fd_check(f"hist{L}/acc", m, p, loss, grad)
    m, p = _hist(L=L)
    loss, grad, _ = _roll_closures(m)
    _fd_check(f"hist{L}/rollout", m, p, loss, grad, n_coord=120)


def test_gradcheck_hist_rollout_window_longer_than_warmup():
    m, p = _hist(L=8, hidden=6)
    loss, grad, _ = _roll_closures(m, horizon=10, warmup=2)
    _fd_check("hist8/rollout-w2", m, p, loss, grad, n_coord=100)


def test_write_gradcheck_log():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "gradcheck_log.json").write_text(json.dumps(GC_LOG, indent=2))


# ------------------------------------------------------------------ memoryless limit
@pytest.mark.parametrize("variant", ["unconstrained", "monotone"])
def test_memoryless_limit_equals_stage1(variant):
    m, p = _lag(variant, rho=-np.inf)
    base = MLPModel(variant, MEAN, STD, np.float64)
    pm = {k: p[k] for k in KEYS}
    assert m.effective(p)["gamma"] == 0.0
    rng = np.random.default_rng(2)
    n = 50
    X = np.stack([rng.normal(20, 5, n), rng.normal(0, 1, n), rng.normal(12, 3, n)], 1)
    y = rng.normal(0, 1, n)
    batch = (X, y, rng.normal(0, 1, n))
    g1, g2 = base.zeros_like_params(), m.zeros_like_params()
    l1 = base.acc_loss(base.effective(pm), (X, y), g1)
    l2 = m.acc_loss(m.effective(p), batch, g2)
    assert l1 == l2
    for k in KEYS:
        assert np.array_equal(g1[k], g2[k]), k
    seg = _traj(7, 1 + 13)
    for mm in (base, m):
        mm.net.std = LSTD.copy()
        mm.std = LSTD.copy()
    g1, g2 = base.zeros_like_params(), m.zeros_like_params()
    l1 = base.rollout_loss(base.effective(pm), seg[:, 1:], 0.1, 12, 4, g1)
    l2 = m.rollout_loss(m.effective(p), seg, 0.1, 12, 4, g2)
    assert l1 == l2
    for k in KEYS:
        assert np.array_equal(g1[k], g2[k]), k
    assert np.all(m.param_grads(p, g2)["rho"] == 0.0)
    # forward predictions of the bound stateful lag equal the memoryless net for any state
    bl, bm = m.bound(p), base.bound(pm)
    pre = {"a_prev": rng.normal(size=n), "a_start": rng.normal(size=n)}
    a, _ = bl.step(bl.init_state(pre), X)
    b, _ = bm.step(None, X)
    assert np.array_equal(a, b)


def test_lag_init_gamma_and_param_count():
    m = LagModel("unconstrained", MEAN, STD, np.float32, tau0=0.3)
    p = m.init_params(0)
    assert abs(float(m.effective(p)["gamma"]) - np.exp(-0.1 / 0.3)) < 1e-6
    assert sum(v.size for v in p.values()) == 4482
    for tau in (0.1, 1.0):
        pt = LagModel("monotone", MEAN, STD, np.float32, tau0=tau).init_params(0)
        assert abs(1 / (1 + np.exp(-pt["rho"][0])) - np.exp(-0.1 / tau)) < 1e-6
    for L in (10, 30):
        h = HistModel(MEAN, STD, np.float32, L=L)
        pp = h.init_params(0)
        assert sum(v.size for v in pp.values()) == h.n_params() == (3 * L * 36 + 36 + 36 * 36 + 36 + 36 + 1)
        assert all(v.dtype == np.float32 for v in pp.values())
        assert h.n_params() == {10: 2485, 30: 4645}[L]
    a = HistModel(MEAN, STD, np.float32, L=10).init_params(3)
    b = HistModel(MEAN, STD, np.float32, L=10).init_params(3)
    assert all(np.array_equal(a[k], b[k]) for k in KEYS)


# ------------------------------------------------------------------ one-step lag recursion / history windows
def test_lag_rollout_matches_manual_recursion():
    m, p = _lag("unconstrained", rho=-0.2)
    eff = m.effective(p)
    seg = _traj(3, 1 + 9)
    gam = eff["gamma"]
    x, v, a_prev = seg[0, 1].copy(), seg[1, 1].copy(), seg[4, 0].copy()
    xs, vs = [x], [v]
    for k in range(8):
        f = m.net.forward(eff, np.stack([seg[2, 1 + k] - x, seg[3, 1 + k] - v, v], 1))
        a = gam * a_prev + (1 - gam) * f
        v = np.maximum(v + 0.1 * a, 0)
        x = x + 0.1 * v
        a_prev = a
        xs.append(x), vs.append(v)
    # direct comparison of the loss using the manual trajectory (loss scales = the model's input std)
    VT, XT, XL = seg[1], seg[0], seg[2]
    ev = np.array([(vs[k + 1] - VT[1 + k + 1]) / STD[2] for k in range(4, 8)])
    eg = np.array([((XL[1 + k + 1] - xs[k + 1]) - (XL[1 + k + 1] - XT[1 + k + 1])) / STD[0] for k in range(4, 8)])
    expect = 0.5 * (np.mean(ev ** 2) + np.mean(eg ** 2))
    got = m.rollout_loss(eff, seg, 0.1, 8, 4)
    assert abs(got - expect) < 1e-12 * max(1.0, abs(expect))


def test_history_window_gather_and_rollout_windows():
    X = np.arange(30, dtype=np.float64).reshape(10, 3)
    w = D2.gather_windows(X, np.array([4, 9]), 3)
    assert w.shape == (2, 3, 3)
    assert np.array_equal(w[0, :, 0], [6, 9, 12]) and np.array_equal(w[1, :, 0], [21, 24, 27])


def test_hist_rollout_equals_stepwise_bound_system():
    """The batched rollout (training) and the stateful step API (replay) produce the same trajectory."""
    m, p = _hist(L=4, hidden=8, seed=2)
    eff = m.effective(p)
    seg = _traj(5, 3 + 20 + 1, seed=4)
    P = 3
    b = m.bound(p)
    hist = np.stack([seg[2, :P] - seg[0, :P], seg[3, :P] - seg[1, :P], seg[1, :P]], 2).transpose(1, 0, 2)
    st = b.init_state({"hist": hist})
    x, v = seg[0, P].copy(), seg[1, P].copy()
    # reference rollout loss via manual stepping
    xs, vs = [x], [v]
    for k in range(20):
        a, st = b.step(st, np.stack([seg[2, P + k] - x, seg[3, P + k] - v, v], 1))
        v = np.maximum(v + 0.1 * a, 0)
        x = x + 0.1 * v
        xs.append(x), vs.append(v)
    ev = np.array([(vs[k + 1] - seg[1, P + k + 1]) / STD[2] for k in range(8, 20)])
    eg = np.array([((seg[2, P + k + 1] - xs[k + 1]) - (seg[2, P + k + 1] - seg[0, P + k + 1])) / STD[0] for k in range(8, 20)])
    expect = 0.5 * (np.mean(ev ** 2) + np.mean(eg ** 2))
    got = m.rollout_loss(eff, seg, 0.1, 20, 8)
    assert abs(got - expect) < 1e-11 * max(1.0, expect)


# ------------------------------------------------------------------ no future leak
def test_history_model_input_does_not_depend_on_future_follower_data():
    m, p = _hist(L=4, hidden=8, seed=3)
    eff = m.effective(p)
    seg = _traj(4, 3 + 14 + 1, seed=7)
    k0 = 9                                             # perturb follower x, v, a strictly AFTER rollout step k0 state
    seg2 = seg.copy()
    seg2[0, 3 + k0 + 1:] += 5.0
    seg2[1, 3 + k0 + 1:] += 3.0
    seg2[4, 3 + k0 + 1:] += 1.0
    # truncating the horizon at k0+1 transitions: follower data beyond index 3+k0+1 are never read as inputs, only as scored
    # targets; the rollout trajectory (hence all model inputs up to step k0) is identical.
    def traj(sg, H):
        P = 3
        b = m.bound(p)
        hist = np.stack([sg[2, :P] - sg[0, :P], sg[3, :P] - sg[1, :P], sg[1, :P]], 2).transpose(1, 0, 2)
        st = b.init_state({"hist": hist})
        x, v = sg[0, P].copy(), sg[1, P].copy()
        outs = []
        for k in range(H):
            xin = np.stack([sg[2, P + k] - x, sg[3, P + k] - v, v], 1)
            a, st = b.step(st, xin)
            outs.append((xin.copy(), a.copy()))
            v = np.maximum(v + 0.1 * a, 0)
            x = x + 0.1 * v
        return outs
    o1, o2 = traj(seg, k0 + 1), traj(seg2, k0 + 1)
    for (x1, a1), (x2, a2) in zip(o1, o2):
        assert np.array_equal(x1, x2) and np.array_equal(a1, a2)
    # acc-batch windows: row t's window only contains samples <= t
    Xf = np.random.default_rng(0).normal(size=(50, 3))
    t = 30
    w1 = D2.gather_windows(Xf, np.array([t]), 6)
    Xp = Xf.copy()
    Xp[t + 1:] += 100.0
    assert np.array_equal(w1, D2.gather_windows(Xp, np.array([t]), 6))
    # lag: recorded a at t is never an input for row t (only a_{t-1})
    import pandas as pd
    fr = pd.DataFrame({"run_id": "r", "chunk_id": ["c"] * 5 + ["d"] * 5, "t": np.round(np.r_[np.arange(5), np.arange(5)] * 0.1, 1)})
    assert np.array_equal(D2.run_lengths(fr), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    fr.loc[7, "t"] += 0.5
    assert np.array_equal(D2.run_lengths(fr), [0, 1, 2, 3, 4, 0, 1, 0, 0, 1])


# ------------------------------------------------------------------ real data: equivalence with Stage 1, determinism
@pytest.fixture(scope="module")
def arrays():
    from phantomjam.stage0 import s1_data
    from phantomjam.stage1.data import load_arrays
    if not s1_data.PAIRS.exists():
        pytest.skip("pairs.parquet missing")
    return load_arrays()


def test_prepared_valid_rows_and_segments(arrays):
    arr = arrays["ACC-max"]
    prep = D2.Prepared(arr)
    for split, fr in (("train", arr.train_frame), ("val", arr.val_frame)):
        run = prep.run[split]
        assert len(run) == len(fr) and run.min() == 0
        tt, a = fr["t"].to_numpy(), fr["a"].to_numpy()
        i = np.flatnonzero(run >= 3)[:200]
        assert np.allclose(tt[i] - tt[i - 3], 0.3, atol=1e-3)
        assert np.array_equal(prep.aprev[split][i], arr.ytr[i - 1] if split == "train" else arr.yv[i - 1])
        assert np.array_equal(fr["chunk_id"].to_numpy()[i], fr["chunk_id"].to_numpy()[i - 3])
    # segments: rows consistent with the pair table (recorded a before the start sample)
    ch = prep.chunks(1 + 81)
    seg = D2.sample_segments(ch, 4, np.random.default_rng(0), 82)
    assert seg.shape == (5, 82, 4) and np.isfinite(seg).all()
    vs = prep.val_segments(82, 16)
    assert vs.shape[0] == 5 and vs.shape[1] == 82


def test_stage2_mlp_path_reproduces_stage1_training(arrays):
    from phantomjam.stage1.train import train_one as t1
    from phantomjam.stage2.train import train_one as t2
    cfg = dict(weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
               rollout_segments=32)
    a = t1(arrays["ACC-max"], cfg, 11)
    b = t2(arrays["ACC-max"], {**cfg, "model": "mlp"}, 11)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in KEYS)
    assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]


@pytest.mark.parametrize("model,extra", [("lag", {}), ("history", {"history_len": 5})])
def test_determinism_and_finite(arrays, model, extra):
    from phantomjam.stage2.train import train_one
    cfg = dict(model=model, weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
               rollout_segments=32, **extra)
    a = train_one(arrays["ACC-max"], cfg, 7)
    b = train_one(arrays["ACC-max"], cfg, 7)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in a["params"])
    assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]
    assert np.isfinite([h["val_total"] for h in a["history"]]).all()
    c = train_one(arrays["ACC-max"], cfg, 8)
    assert not np.array_equal(a["params"]["W2"], c["params"]["W2"])


def test_training_reduces_loss_lag_hist(arrays):
    from phantomjam.stage2.train import train_one
    for model, extra in (("lag", {}), ("history", {"history_len": 5})):
        cfg = dict(model=model, weights="unconstrained", rollout_weight=1.0, max_epochs=3, patience=10,
                   steps_per_epoch=30, rollout_segments=48, **extra)
        r = train_one(arrays["ACC-max"], cfg, 0)
        h = r["history"]
        assert r["best_val"] < h[0]["val_total"] or h[-1]["val_total"] < h[0]["val_total"]
        assert np.isfinite([x["val_total"] for x in h]).all()




# ------------------------------------------------------------------ lag_acc_mode = "u"
def _lag_u(variant="unconstrained", lag_init="prev"):
    m = LagModel(variant, MEAN, STD, np.float64, tau0=0.3, lag_init=lag_init, lag_acc_mode="u")
    _, p = _lag(variant, lag_init=lag_init)
    return m, p


@pytest.mark.parametrize("variant", ["unconstrained", "monotone"])
def test_gradcheck_lag_u_mode(variant):
    m, p = _lag_u(variant)
    rng = np.random.default_rng(4)
    n = 40
    X = np.stack([rng.normal(20, 5, n), rng.normal(0, 1, n), rng.normal(12, 3, n)], 1)
    batch = (X, rng.normal(0, 1, n))

    def loss(q):
        return m.acc_loss(m.effective(q), batch)

    def grad(q):
        g = m.zeros_like_params()
        m.acc_loss(m.effective(q), batch, g)
        return m.param_grads(q, g)
    g = grad(p)
    assert g["rho"][0] == 0.0                                   # acc loss does not touch gamma
    pp = {k: v for k, v in p.items() if k != "rho"}
    _fd_check(f"lag-u-{variant}/acc", m, pp, lambda q: loss({**q, "rho": p["rho"]}),
              lambda q: {k: v for k, v in grad({**q, "rho": p["rho"]}).items() if k != "rho"})
    m, p = _lag_u(variant)
    loss, grad, _ = _roll_closures(m)
    _fd_check(f"lag-u-{variant}/rollout", m, p, loss, grad, n_coord=120)
    assert abs(grad(p)["rho"][0]) > 1e-8                        # gamma learned through rollout only


def test_lag_u_mode_rw0_theta_updates_bit_identical_to_stage1_mlp(arrays):
    """rollout_weight=0: only the acc path acts -> theta identical to the Stage-1 mlp path, rho unchanged.
    (lag_init='first' => prehist 0 => same segment length / chunk filter => same RNG stream as mlp.)"""
    from phantomjam.stage2.train import train_one
    base = dict(weights="unconstrained", rollout_weight=0.0, max_epochs=2, patience=10, steps_per_epoch=6,
                rollout_segments=16)
    a = train_one(arrays["ACC-max"], {**base, "model": "mlp"}, 5)
    b = train_one(arrays["ACC-max"], {**base, "model": "lag", "lag_acc_mode": "u", "lag_init": "first"}, 5)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in KEYS)
    m = b["model"]
    init_rho = m.init_params(5)["rho"]
    assert np.array_equal(b["params"]["rho"], init_rho)
    assert [h["val_acc"] for h in a["history"]] == [h["val_acc"] for h in b["history"]]
