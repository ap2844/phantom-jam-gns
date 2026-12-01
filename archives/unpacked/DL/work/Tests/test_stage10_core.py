"""Stage 10 unit tests: float64 finite-difference checks of every new loss term, option-off bit-identity with the stage-6 trainer,
noise arms, bounded init, margins, config / queue plumbing. Synthetic data only (no real data, no heavy compute)."""
import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage1 import data as D
from phantomjam.stage1.losses import acc_loss, rollout_loss
from phantomjam.stage1.nets import AccNet, KEYS
from phantomjam.stage6 import train as T6
from phantomjam.stage10 import gnet as G
from phantomjam.stage10 import margins as M
from phantomjam.stage10 import train as T

MEAN = np.array([20.0, 0.0, 15.0])
STD = np.array([8.0, 1.0, 5.0])


def rand_params(net, seed=0, scale=0.5):
    p = net.init_params(seed)
    rng = np.random.default_rng(seed + 7)
    return {k: (v + scale * 0.2 * rng.standard_normal(v.shape)).astype(v.dtype) for k, v in p.items()}


def fd_check(loss_and_grad, params, n_per=6, h=1e-6, tol=2e-5, seed=0):
    """loss_and_grad(params) -> (loss, grads dict). Central FD on random entries; returns worst relative error."""
    rng = np.random.default_rng(seed)
    _, g = loss_and_grad(params)
    worst = 0.0
    for k in params:
        flat = params[k].reshape(-1)
        idx = rng.choice(flat.size, size=min(n_per, flat.size), replace=False)
        for i in idx:
            old = flat[i]
            flat[i] = old + h
            lp, _ = loss_and_grad(params)
            flat[i] = old - h
            lm, _ = loss_and_grad(params)
            flat[i] = old
            fd = (lp - lm) / (2 * h)
            an = g[k].reshape(-1)[i]
            worst = max(worst, abs(fd - an) / max(abs(fd), abs(an), 1e-6))
    assert worst < tol, worst
    return worst


CASES = [("tanh", None), ("softplus", None), ("silu", None), ("tanh", (0.3, 2.0)), ("silu", (-1.0, 3.0))]


def make_net(act, bound, dtype=np.float64):
    return G.GNet(MEAN, STD, dtype, act, *(bound or (None, None)))


@pytest.mark.parametrize("act,bound", CASES)
def test_fd_acc_loss(act, bound):
    net = make_net(act, bound)
    rng = np.random.default_rng(1)
    X = np.stack([rng.uniform(5, 40, 50), rng.normal(0, 1, 50), rng.uniform(5, 25, 50)], 1)
    y = rng.normal(0, 1, 50)
    p = rand_params(net)

    def f(pp):
        eff = net.effective(pp)
        geff = net.zeros_like_params()
        loss = acc_loss(net, eff, X, y, geff, scale=1.3)
        return 1.3 * loss, net.param_grads(pp, geff)
    fd_check(f, p)


@pytest.mark.parametrize("act,bound", CASES)
def test_fd_rollout_loss_g(act, bound):
    net = make_net(act, bound)
    rng = np.random.default_rng(2)
    n, H, W = 4, 10, 3
    xl = np.cumsum(rng.uniform(0.8, 1.2, (H + 1, n)), 0) + 30
    vl = np.full((H + 1, n), 10.0) + rng.normal(0, 0.2, (H + 1, n))
    v = np.full((H + 1, n), 10.0) + rng.normal(0, 0.3, (H + 1, n))
    x = np.cumsum(v * 0.1, 0)
    seg = np.stack([x, v, xl, vl])
    p = rand_params(net, 3)

    def f(pp):
        eff = net.effective(pp)
        geff = net.zeros_like_params()
        loss = G.rollout_loss_g(net, eff, seg, STD, 0.1, H, W, geff, scale=0.7)
        return 0.7 * loss, net.param_grads(pp, geff)
    fd_check(f, p, tol=5e-5)


def test_rollout_loss_g_equals_stage1_bitwise():
    rng = np.random.default_rng(5)
    n, H, W = 6, 12, 4
    seg = np.ascontiguousarray(np.stack([np.cumsum(rng.uniform(0.9, 1.1, (H + 1, n)), 0) * 0.0 + np.arange(H + 1)[:, None] * 1.0,
                                         np.full((H + 1, n), 10.0), np.arange(H + 1)[:, None] * 1.0 + 30 + np.zeros((1, n)),
                                         np.full((H + 1, n), 10.0) + rng.normal(0, .2, (H + 1, n))]), np.float32)
    a, g = AccNet("unconstrained", MEAN, STD), G.GNet(MEAN, STD)
    p = a.init_params(3)
    ea, eg = a.effective(p), g.effective(p)
    ga, gg = a.zeros_like_params(), g.zeros_like_params()
    la = rollout_loss(a, ea, seg, STD, 0.1, H, W, ga, 1.0)
    lg = G.rollout_loss_g(g, eg, seg, STD, 0.1, H, W, gg, 1.0)
    assert la == lg
    for k in KEYS:
        assert np.array_equal(ga[k], gg[k])


def test_pull_penalty_fd_and_zero_at_ref():
    net = make_net("tanh", None)
    p = rand_params(net, 4)
    ref = rand_params(net, 5)

    def f(pp):
        g = {k: np.zeros_like(v) for k, v in pp.items()}
        return G.pull_penalty(pp, ref, 2.5, g), g
    fd_check(f, p, tol=1e-6)
    z = {k: np.zeros_like(v) for k, v in p.items()}
    assert G.pull_penalty(p, p, 3.0, z) == 0.0 and all(not v.any() for v in z.values())


@pytest.mark.parametrize("act,bound", [("tanh", None), ("silu", (0.0, 3.0))])
def test_fd_ar1_nll(act, bound):
    net = make_net(act, bound)
    rng = np.random.default_rng(6)
    win = np.stack([rng.uniform(5, 40, (4, 9)), rng.normal(0, 1, (4, 9)), rng.uniform(5, 25, (4, 9)), rng.normal(0, 1, (4, 9))], -1)
    p = rand_params(net, 7)
    u0, ls0 = 0.4, -0.3

    def f(pp):
        eff = net.effective(pp)
        geff = net.zeros_like_params()
        loss, _, _ = G.ar1_nll(net, eff, win, u0, ls0, geff, scale=1.0)
        return loss, net.param_grads(pp, geff)
    fd_check(f, p)
    eff = net.effective(p)
    _, du, dls = G.ar1_nll(net, eff, win, u0, ls0)
    h = 1e-6
    fu = (G.ar1_nll(net, eff, win, u0 + h, ls0)[0] - G.ar1_nll(net, eff, win, u0 - h, ls0)[0]) / (2 * h)
    fl = (G.ar1_nll(net, eff, win, u0, ls0 + h)[0] - G.ar1_nll(net, eff, win, u0, ls0 - h)[0]) / (2 * h)
    assert abs(fu - du) < 1e-6 * max(1, abs(fu)) and abs(fl - dls) < 1e-6 * max(1, abs(fl))


def test_ar1_nll_rho0_is_gaussian_mse():
    net = make_net("tanh", None)
    rng = np.random.default_rng(8)
    win = np.stack([rng.uniform(5, 40, (3, 6)), rng.normal(0, 1, (3, 6)), rng.uniform(5, 25, (3, 6)), rng.normal(0, 1, (3, 6))], -1)
    eff = net.effective(rand_params(net, 1))
    ls = np.log(0.7)
    loss, _, _ = G.ar1_nll(net, eff, win, 0.0, ls)
    r = win[:, :, 3] - net.forward(eff, win[:, :, :3].reshape(-1, 3)).reshape(3, 6)
    assert abs(loss - np.mean(0.5 * (np.log(0.49) + r ** 2 / 0.49))) < 1e-12


@pytest.mark.parametrize("act,bound", CASES)
def test_input_grad_matches_fd(act, bound):
    net = make_net(act, bound)
    eff = net.effective(rand_params(net, 2))
    x = np.array([[20.0, 0.3, 12.0], [8.0, -0.5, 6.0]])
    a, dx = G.input_grad(net, eff, x)
    for j in range(3):
        h = 1e-6
        xp, xm = x.copy(), x.copy()
        xp[:, j] += h
        xm[:, j] -= h
        fd = (net.forward(eff, xp) - net.forward(eff, xm)) / (2 * h)
        assert np.allclose(fd, dx[:, j], rtol=1e-5, atol=1e-8)
    # AccNet (plain) path of the same helper
    pn = AccNet("unconstrained", MEAN, STD, np.float64)
    pe = pn.effective(pn.init_params(1))
    _, dxp = G.input_grad(pn, pe, x)
    g1 = G.GNet(MEAN, STD, np.float64)
    assert np.allclose(dxp, G.input_grad(g1, pe, x)[1])


def test_bounded_init_reproduces_linear_net_where_unsaturated():
    net = AccNet("unconstrained", MEAN, STD, np.float64)
    p = net.init_params(3)
    c, r = G.bound_from_quantiles(np.random.default_rng(0).normal(0, 1, 100000), 0.1, 99.9)
    bp = G.bounded_init_from_linear(p, c, r)
    gb = G.GNet(MEAN, STD, np.float64, "tanh", c, r)
    x = np.array([[20.0, 0.3, 12.0], [8.0, -0.5, 6.0]])
    lin = net.forward(net.effective(p), x)
    out = gb.forward(gb.effective(bp), x)
    assert np.allclose(out, c + r * np.tanh((lin - c) / r)) and np.all(np.abs(out - c) < r)
    assert np.allclose(out, lin, atol=0.05)           # small initial outputs: identity to < 5 cm/s^2


# ------------------------------------------------------------------ synthetic arrays + bit identity
def synth_arrays(seed=0, n_chunks=6, L=140):
    rng = np.random.default_rng(seed)
    rows = []
    for ci in range(n_chunks):
        t = np.arange(L) * 0.1
        vl = 12 + 2 * np.sin(0.15 * t + ci) + 0.1 * rng.standard_normal(L)
        v = np.empty(L)
        x = np.empty(L)
        xl = 40 + np.cumsum(vl) * 0.1
        v[0], x[0] = 12.0, 0.0
        a = np.empty(L)
        for k in range(L):
            gap = xl[k] - x[k]
            a[k] = 0.3 * (gap - 25 - 1.2 * v[k]) * 0.1 + 0.8 * (vl[k] - v[k])
            if k + 1 < L:
                v[k + 1] = max(v[k] + 0.1 * a[k], 0)
                x[k + 1] = x[k] + 0.1 * v[k + 1]
        rows.append(pd.DataFrame({"run_id": f"r{ci % 2}", "chunk_id": ci, "t": t, "x": x, "v": v, "x_lead": xl, "v_lead": vl,
                                  "gap": xl - x, "dv": vl - v, "a": a,
                                  "follower_vehicle": "Audi(A6)" if ci % 2 == 0 else "BMW(X5)",
                                  "leader_vehicle": "Audi(A8)" if ci % 3 == 0 else "Tesla(Model3)"}))
    fr = pd.concat(rows, ignore_index=True)
    tr, va = fr[fr.chunk_id < n_chunks - 2], fr[fr.chunk_id >= n_chunks - 2]
    mean, std = tr[D.INPUT_COLUMNS].to_numpy(np.float64).mean(0), tr[D.INPUT_COLUMNS].to_numpy(np.float64).std(0)
    return D.ControllerArrays(name="syn", mean=mean.astype(np.float32), std=std.astype(np.float32),
                              Xtr=tr[D.INPUT_COLUMNS].to_numpy(np.float32), ytr=tr["a"].to_numpy(np.float32),
                              Xv=va[D.INPUT_COLUMNS].to_numpy(np.float32), yv=va["a"].to_numpy(np.float32),
                              train_frame=tr, val_frame=va)


TINY = dict(horizon=20, warmup=8, rollout_segments=8, steps_per_epoch=3, batch_size=64, max_epochs=3, patience=10)


def same(a, b):
    assert set(a["params"]) == set(b["params"])
    for k in a["params"]:
        assert np.array_equal(a["params"][k], b["params"][k]), k
    assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]


def test_options_off_is_bit_identical_to_stage6_scratch_and_finetune():
    arr = synth_arrays()
    ref = T6.train_mlp(arr, TINY, 3)
    off = T.train_g(arr, {**TINY, "act": "tanh", "pull_lambda": 0.0, "noise_arm": "", "lik": False, "fixed_budget": False}, 3)
    same(ref, off)
    init = {k: v for k, v in ref["params"].items()}
    f6 = T6.train_mlp(arr, {**TINY, "lr": 3e-4}, 11, init_params=init, include_init=True)
    f10 = T.train_g(arr, {**TINY, "lr": 3e-4}, 11, init_params=init, include_init=True)
    same(f6, f10)
    # clean arm is also the same stream as plain training (no noise drawn, targets untouched)
    same(ref, T.train_g(arr, {**TINY, "noise_arm": "clean"}, 3))


def test_new_options_change_things_and_run():
    arr = synth_arrays()
    base = T.train_g(arr, TINY, 3)
    init = base["params"]
    pull = T.train_g(arr, {**TINY, "lr": 3e-4, "pull_lambda": 50.0}, 5, init_params=init)
    free = T.train_g(arr, {**TINY, "lr": 3e-4}, 5, init_params=init)
    d = lambda r: sum(float(np.sum((r["params"][k] - init[k]) ** 2)) for k in init)  # noqa: E731
    assert d(pull) < d(free)
    for extra in ({"act": "softplus"}, {"act": "silu"}, {"noise_arm": "corrected"}, {"noise_arm": "sham", "fixed_budget": True},
                  {"noise_arm": "partial", "noise_alpha": 0.5}, {"lik": True}):
        r = T.train_g(arr, {**TINY, **extra}, 3)
        assert all(np.isfinite(v).all() for v in r["params"].values()) and "final_params" in r
    r = T.train_g(arr, {**TINY, "lik": True}, 3)
    assert -1 < r["ar1"]["rho"] < 1 and r["ar1"]["sigma"] > 0
    fb = T.train_g(arr, {**TINY, "fixed_budget": True, "patience": 1, "max_epochs": 4}, 3)
    assert fb["epochs_run"] == 4


def test_noise_arm_definitions():
    rng_ = np.random.default_rng(0)
    X = np.stack([rng_.uniform(5, 40, 5000), rng_.normal(0, 1, 5000), rng_.uniform(5, 25, 5000)], 1).astype(np.float32)
    y = rng_.normal(0, 1, 5000).astype(np.float32)
    sd, eta = 4.0, 0.05

    def run(arm, alpha=1.0):
        return T.noise_batch(arm, X, y, sd, eta, alpha, np.random.default_rng(1))
    Xp, yp = run("plain")
    assert np.array_equal(yp, y)
    d = Xp[:, 2] - X[:, 2]
    assert np.allclose(Xp[:, 1], X[:, 1] - d, atol=1e-5) and np.array_equal(Xp[:, 0], X[:, 0])
    assert abs(d.std() - eta * sd) < 0.01
    Xc, yc = run("corrected")
    assert np.allclose(yc, y - d / 0.1, atol=1e-3) and np.array_equal(Xc, Xp)
    Xh, yh = run("partial", 0.5)
    assert np.allclose(yh, y - 0.5 * d / 0.1, atol=1e-3)
    Xs, ys = run("sham")
    corr = np.corrcoef(ys - y, d)[0, 1]
    assert abs(corr) < 0.05 and abs((ys - y).std() - d.std() / 0.1) < 0.1 * d.std() / 0.1   # independent, same variance
    # corrected target covaries with the input noise (-1/dt), plain does not
    assert np.corrcoef(yc - y, d)[0, 1] < -0.99


def test_slot_arrays_and_fallback():
    arr = synth_arrays()
    a = T.slot_arrays(arr, ("Audi(A6)", None))
    assert set(a.train_frame.follower_vehicle.astype(str)) == {"Audi(A6)"}
    assert np.array_equal(a.mean, arr.mean)
    with pytest.raises(T.SlotThin):
        T.slot_arrays(arr, ("Mercedes(AClass)", None))
    assert len(T.slot_keys("pair")) == 20 and len(T.slot_keys("leader")) == 5 and T.slot_keys("type") == [(None, None)]


def test_fit_slot_fallback_stores_parent(tmp_path):
    arr = synth_arrays()
    base = T.train_g(arr, TINY, 2)
    T.save_run(tmp_path / "p", {"id": "P", "weights": "unconstrained"}, "ACC-min", (None, None), 0, arr, base, 1.0, "x")
    entry = {**T.DEFAULTS, "id": "X", "model": "v-ft", "key": "follower", "parent": "P", **TINY, "bound": True}
    roots = {"stage1": tmp_path}
    (tmp_path / "runs" / "P").mkdir(parents=True)
    (tmp_path / "p").rename(tmp_path / "runs" / "P" / "ACC-min_seed0")
    pdir = T.parent_dir({**entry, "parent_src": "stage1"}, "ACC-min", 0, roots)
    res, used, extra = T.fit_slot(entry, "ACC-min", ("Mercedes(AClass)", None), 0, arr, pdir=pdir)
    assert extra["fallback_parent"] and extra["bound_r"] > 0
    res2, _, extra2 = T.fit_slot(entry, "ACC-min", ("Audi(A6)", None), 0, arr, pdir=pdir)
    assert not extra2["fallback_parent"]
    T.save_run(tmp_path / "s", entry, "ACC-min", ("Audi(A6)", None), 0, used, res2, 1.0, "x", extra2)
    b = T.load_g(tmp_path / "s")
    assert b.net.bound and np.isfinite(b(np.array([[20.0, 0, 10.0]], np.float32))).all()


def test_margin_equilibrium_and_formula():
    class Lin:                      # a = 0.2 (s - 10 - 1.5 v) + 0.5 dv - 0.1 v  (analytic derivatives f_s .2, f_dv .5, f_v -.4)
        def __init__(self):
            self.net = AccNet("unconstrained", MEAN, STD, np.float64)
            self.eff = self.net.effective(self.net.init_params(0))

        def __call__(self, x):
            return 0.2 * (x[:, 0] - 10 - 1.5 * x[:, 2]) + 0.5 * x[:, 1] - 0.1 * x[:, 2]
    s = M.equilibrium(Lin(), 10.0, 5.0, 60.0)
    assert abs(s - (10 + 15 + 5)) < 0.2
    assert M.equilibrium(Lin(), 10.0, 40.0, 60.0) is None          # all-positive range: no sign change
    fr = pd.DataFrame({"v": np.random.default_rng(0).uniform(2, 20, 4000), "gap": np.random.default_rng(1).uniform(5, 50, 4000)})
    bins = M.support_bins(fr, 4)
    assert len(bins) == 4 and all(b["gap_lo"] < b["gap_hi"] for b in bins)
    net = AccNet("unconstrained", MEAN, STD)
    fn = type("B", (), {})()
    fn.net, fn.eff = net, net.effective(net.init_params(1))
    fn.__class__.__call__ = lambda self, x: self.net.forward(self.eff, x)
    r = M.margin_at(fn, 12.0, 0.5, 200.0)
    if r:
        assert abs(r["margin"] - (0.5 * r["f_v"] ** 2 - r["f_dv"] * r["f_v"] - r["f_s"])) < 1e-12


def test_isotonic_pav():
    from phantomjam.stage10.summarize import pav
    rng = np.random.default_rng(0)
    x = rng.uniform(0.8, 1.4, 60)
    y = x + rng.normal(0, 0.05, 60)
    f = pav(x, y)
    g = f(np.linspace(0.8, 1.4, 50))
    assert np.all(np.diff(g) >= -1e-12)


def test_config_waves_tasks():
    from phantomjam.stage10 import sweep as S
    cfg = S.load_config(S.DEFAULT_CONFIG)
    ids = [i["id"] for i in cfg["items"]]
    assert ids == ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9"]
    i4 = [cfg["runs"][r] for r in S.item_of(cfg, "I4")["runs"]]
    w = S.waves(i4)
    assert [sorted(e["id"] for e in x) for x in w] == [["U-roll-silu", "U-roll-softplus"], ["V-ft-silu", "V-ft-softplus"]]
    assert len(S.full_tasks([cfg["runs"]["V-ft-pair"]])) == 3 * 20 * 5
    assert len(S.full_tasks([cfg["runs"]["V-ft-shrink1"]])) == 3 * 4 * 5
    assert len(S.full_tasks([cfg["runs"]["N-plain"]])) == 15
    from phantomjam.stage10 import queue as Q
    assert Q.steps_of(S.item_of(cfg, "I1")) == ["sweep", "cv", "evaluate"]
    assert Q.steps_of(S.item_of(cfg, "I7")) == ["evaluate"]
    assert Q.steps_of(S.item_of(cfg, "I3")) == ["sweep", "evaluate"]


def test_queue_retry_and_continue(tmp_path, monkeypatch):
    """A failing step is retried once with half the workers and the queue continues with the next step / item."""
    from phantomjam.stage10 import queue as Q
    calls = []

    def fake_call(cmd, cwd=None, stdout=None, stderr=None):
        item = cmd[cmd.index("--item") + 1]
        step = "evaluate" if "evaluate" in cmd[3] else ("cv" if "--cv" in cmd else "sweep")
        w = int(cmd[cmd.index("--workers") + 1]) if "--workers" in cmd else 0
        calls.append((item, step, w))
        return 1 if item == "I1" and step == "sweep" else 0
    monkeypatch.setattr(Q.subprocess, "call", fake_call)
    rc = Q.main(["--out", str(tmp_path), "--workers", "14", "--only", "I1", "--only", "I7"])
    assert rc == 0
    assert calls[:2] == [("I1", "sweep", 14), ("I1", "sweep", 7)]
    assert ("I1", "cv", 14) in calls and ("I1", "evaluate", 0) in calls and ("I7", "evaluate", 0) in calls
    assert (tmp_path / "markers" / "I1.sweep.failed.json").exists() and (tmp_path / "markers" / "I7.evaluate.done.json").exists()
    n = len(calls)
    Q.main(["--out", str(tmp_path), "--workers", "14", "--only", "I1", "--only", "I7"])   # resume: only the failed step re-runs
    assert len(calls) == n + 2


