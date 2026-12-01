"""Stage 5 tests: fast GRU/LSTM (FD grads, param counts, stage3-GRU equivalence, replay modes), cf/sign penalties
(FD grads incl. second-order path, weight-0 bit identity, determinism)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

import phantomjam.stage0  # noqa: E402,F401
from phantomjam.stage1.nets import KEYS, AccNet  # noqa: E402
from phantomjam.stage2.nets import MLPModel  # noqa: E402
from phantomjam.stage3.gru import GKEYS, GRUModel  # noqa: E402
from phantomjam.stage5 import penalty as PEN, registry  # noqa: E402
from phantomjam.stage5.rnn import FastRNNModel, gru_n_params, lstm_n_params  # noqa: E402

registry.install()
RESULTS = Path(__file__).resolve().parents[1] / "Results" / "stage5"
LOG = {}
MEAN, STD = [20.0, 0.0, 12.0], [5.0, 1.0, 3.0]
LSTD = np.array([0.5, 1.0, 0.3])


def _traj(n, T, seed=1):
    rng = np.random.default_rng(seed)
    vl = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    xl = 100 + np.cumsum(vl * 0.1, 0)
    v = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    x = 80 + np.cumsum(v * 0.1, 0) + rng.normal(0, 0.5, (1, n))
    a = rng.normal(0, 0.5, (T, n))
    return np.stack([x, v, xl, vl, a]).astype(np.float64)


def _rnn(cell, L=4, H=5, seed=0, **kw):
    m = FastRNNModel(cell, MEAN, STD, np.float64, L=L, hidden=H, block=7, **kw)
    p = m.init_params(seed)
    r = np.random.default_rng(seed + 100)
    for k in p:
        p[k] = r.normal(0, 0.6, p[k].shape)
    return m, p


def _batch(L, n=30, seed=9):
    rng = np.random.default_rng(seed)
    win = np.stack([rng.normal(20, 5, (n, L)), rng.normal(0, 1, (n, L)), rng.normal(12, 3, (n, L))], 2)
    return win, rng.normal(0, 1, n)


def _dir_check(name, params, loss_fn, grad, eps=1e-6, ndir=3, seed=4):
    """Random-direction central differences per tensor and jointly vs <grad, d>."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for k in list(params) + [None]:
        for _ in range(ndir):
            d = {kk: (rng.normal(size=v.shape) if (k is None or kk == k) else np.zeros_like(v)) for kk, v in params.items()}
            pp = {kk: params[kk] + eps * d[kk] for kk in params}
            pm = {kk: params[kk] - eps * d[kk] for kk in params}
            fd = (loss_fn(pp) - loss_fn(pm)) / (2 * eps)
            an = sum(float((grad[kk] * d[kk]).sum()) for kk in params)
            err = abs(fd - an) / (abs(fd) + abs(an) + 1e-12)
            if abs(an) > 1e-9:
                worst = max(worst, err)
    LOG[name] = {"max_rel_err": worst}
    assert worst < 1e-6, (name, worst)


# ------------------------------------------------------------------ parameter counts
def test_param_counts():
    assert gru_n_params(64) == 13313 and lstm_n_params(64) == 4 * (64 * 3 + 64 * 64 + 2 * 64) + 64 + 1 == 17729
    for cell, n in (("gru", 13313), ("lstm", 17729)):
        m = FastRNNModel(cell, MEAN, STD, np.float32, L=30, hidden=64)
        p = m.init_params(0)
        assert m.n_params() == sum(v.size for v in p.values()) == n
        assert all(v.dtype == np.float32 for v in p.values())
        b = 1 / 8
        assert all(np.abs(v).max() <= b for v in p.values())


# ------------------------------------------------------------------ equivalence with the stage3 GRU
def test_gru_matches_stage3():
    m5, p = _rnn("gru", L=5, H=6)
    m3 = GRUModel(MEAN, STD, np.float64, L=5, hidden=6)
    assert all(np.array_equal(m3.init_params(2)[k], m5.init_params(2)[k]) for k in GKEYS)
    e3, e5 = m3.effective(p), m5.effective(p)
    batch = _batch(5)
    g3, g5 = m3.zeros_like_params(), m5.zeros_like_params()
    l3, l5 = m3.acc_loss(e3, batch, g3), m5.acc_loss(e5, batch, g5)
    gg = m5.param_grads(p, g5)
    assert abs(l3 - l5) < 1e-12 and max(np.abs(g3[k] - gg[k]).max() for k in GKEYS) < 1e-10
    assert np.abs(m3.predict(e3, batch) - m5.predict(e5, batch)).max() < 1e-12
    for m in (m3, m5):
        m.std = LSTD.copy()
    seg = _traj(6, m5.prehist + 12 + 1, 3)
    g3, g5 = m3.zeros_like_params(), m5.zeros_like_params()
    l3 = m3.rollout_loss(e3, seg, 0.1, 12, 4, g3, 0.7)
    l5 = m5.rollout_loss(m5.effective(p), seg, 0.1, 12, 4, g5, 0.7)
    gg = m5.param_grads(p, g5)
    err = max(np.abs(g3[k] - gg[k]).max() for k in GKEYS)
    LOG["gru_vs_stage3"] = {"loss_abs_diff": abs(l3 - l5), "max_grad_abs_diff": float(err)}
    assert abs(l3 - l5) < 1e-12 and err < 1e-10


# ------------------------------------------------------------------ FD gradient checks
@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_fd_acc(cell):
    m, p = _rnn(cell)
    batch = _batch(m.L)
    loss = lambda q: m.acc_loss(m.effective(q), batch, None)

    def grad_of(q):
        g = m.zeros_like_params()
        m.acc_loss(m.effective(q), batch, g, 1.0)
        return m.param_grads(q, g)
    _dir_check(f"{cell}_acc", p, loss, grad_of(p))


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_fd_rollout(cell):
    m, p = _rnn(cell, L=4, H=5)
    m.std = LSTD.copy()
    seg = _traj(5, m.prehist + 10 + 1, 1)
    loss = lambda q: m.rollout_loss(m.effective(q), seg, 0.1, 10, 3)
    g = m.zeros_like_params()
    m.rollout_loss(m.effective(p), seg, 0.1, 10, 3, g, 1.0)
    _dir_check(f"{cell}_rollout", p, loss, m.param_grads(p, g))


def test_lstm_acc_block_invariance_and_matches_unblocked():
    m, p = _rnn("lstm", L=5, H=4)
    batch = _batch(5, n=25)
    res = []
    for blk in (3, 25, 100):
        m.block = blk
        g = m.zeros_like_params()
        l = m.acc_loss(m.effective(p), batch, g)
        res.append((l, m.param_grads(p, g)))
    for l, g in res[1:]:
        assert abs(l - res[0][0]) < 1e-12 and all(np.abs(g[k] - res[0][1][k]).max() < 1e-11 for k in g)


# ------------------------------------------------------------------ replay components
@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_bound_matches_training_forward_and_window_reset(cell):
    m, p = _rnn(cell, L=5, H=6)
    win, y = _batch(5, n=11)
    a_train = m.predict(m.effective(p), (win, y))
    bw = m.bound(p)
    bw.mode = "window_reset"
    st = bw.init_state({"hist": win[:, :4]})
    a_w, st2 = bw.step(st, win[:, 4])
    assert np.abs(a_w - a_train).max() < 1e-12             # window-reset step == teacher-forced L-window from zero
    bp = m.bound(p)
    a_p, _ = bp.step(bp.init_state({"hist": win[:, :4]}), win[:, 4])
    assert np.abs(a_p - a_train).max() < 1e-12             # persistent warm start over L-1 samples, first step: same math
    # second step differs (persistent keeps the older state, window-reset forgets it)
    x2 = win[:, 4] + 0.5
    a_p2 = bp.step(bp.step(bp.init_state({"hist": win[:, :4]}), win[:, 4])[1], x2)[0]
    a_w2 = bw.step(st2, x2)[0]
    assert np.abs(a_p2 - a_w2).max() > 1e-6


# ------------------------------------------------------------------ penalties
def _mlp_p(net, seed=0, scale=1.5):
    p = net.init_params(seed)
    r = np.random.default_rng(seed + 100)
    for k in ("W1", "W2", "W3"):
        p[k] = r.uniform(-1, 1, p[k].shape) / np.sqrt(p[k].shape[1]) * scale
    for k in ("b1", "b2", "b3"):
        p[k] = r.normal(0, 0.3, p[k].shape)
    return p


def test_partials_match_finite_differences():
    net = AccNet("unconstrained", MEAN, STD, np.float64)
    p = _mlp_p(net)
    eff = net.effective(p)
    X = np.random.default_rng(2).normal([20, 0, 12], [4, 1, 3], (9, 3))
    f_s, g, f_v, _ = PEN.partials_fwd(net, eff, X)
    for j, v in enumerate((f_s, g, f_v)):
        d = np.zeros(3)
        d[j] = 1e-5
        fd = (net.forward(eff, X + d) - net.forward(eff, X - d)) / 2e-5
        assert np.abs(fd - v).max() < 1e-8


@pytest.mark.parametrize("kind,margin", [("sign", 0.5), ("cf", 0.5), ("cf", 50.0), ("cf", -50.0)])
def test_penalty_fd(kind, margin):
    net = AccNet("unconstrained", MEAN, STD, np.float64)
    p = _mlp_p(net, seed=3)
    X = np.random.default_rng(5).normal([20, 0, 12], [4, 1, 3], (40, 3))
    mask = np.random.default_rng(6).random(40) > 0.3 if kind == "cf" else None
    w = 0.7

    def val(q):
        return w * PEN.penalty(net, net.effective(q), X, kind, margin, mask, 1.0, None)

    eff = net.effective(p)
    g = net.zeros_like_params()
    PEN.penalty(net, eff, X, kind, margin, mask, w, g)
    f_s, gg, f_v, _ = PEN.partials_fwd(net, eff, X)
    LOG[f"penalty_{kind}_{margin}"] = {"active_frac_fs_neg": float((f_s < 0).mean()), "frac_gneg": float((gg < 0).mean()),
                                        "frac_fv_pos": float((f_v > 0).mean())}
    assert ((f_s < 0) | (gg < 0) | (f_v > 0)).any()
    _dir_check(f"penalty_{kind}_{margin}", p, val, net.param_grads(p, g))


def test_cf_equilibria_and_penalty_model_gradient_fixed_states():
    net = AccNet("unconstrained", MEAN, STD, np.float64)
    p = _mlp_p(net, seed=11, scale=2.5)
    eff = net.effective(p)
    s, found = PEN.find_equilibria(net, eff, np.linspace(5, 30, 16))
    if found.any():
        a = net.forward(eff, np.stack([s, np.zeros_like(s), np.linspace(5, 30, 16)], 1))
        assert np.abs(a[found]).max() < 1e-6
    # model path: states detached (s* fixed), FD over penalty at fixed X
    m = PEN.PenaltyMLPModel("unconstrained", MEAN, STD, np.float64, penalty_kind="cf", penalty_weight=2.0)
    spd = np.linspace(5, 30, 16)
    X, mask = m.penalty_states(eff, spd)
    g = m.zeros_like_params()
    batch = (np.zeros((3, 3)) + MEAN, np.zeros(3), spd)
    m.acc_loss(eff, batch, g, 0.0)                          # scale 0: only the penalty gradient remains
    val = lambda q: 2.0 * PEN.penalty(net, net.effective(q), X, "cf", 0.5, mask, 1.0, None)
    _dir_check("cf_model_fixed_states", p, val, net.param_grads(p, g))


# ------------------------------------------------------------------ registry / bit identity / determinism
def test_registry_builds():
    assert type(registry.build_model5({"model": "mlp", "weights": "unconstrained"}, MEAN, STD, np.float64)) is MLPModel
    for cfg in ({"penalty_kind": "cf", "penalty_weight": 0.0}, {"penalty_kind": "sign", "penalty_weight": 0},
                {"penalty_kind": "none", "penalty_weight": 1.0}):
        m = registry.build_model5({"model": "mlp", "weights": "unconstrained", **cfg}, MEAN, STD, np.float64)
        assert type(m) is MLPModel
    assert isinstance(registry.build_model5({"model": "mlp", "weights": "unconstrained", "penalty_kind": "sign",
                                             "penalty_weight": 0.1}, MEAN, STD), PEN.PenaltyMLPModel)
    assert registry.build_model5({"model": "gru", "hidden": 64, "history_len": 30}, MEAN, STD).n_params() == 13313
    assert registry.build_model5({"model": "lstm", "hidden": 64, "history_len": 30}, MEAN, STD).n_params() == 17729


@pytest.fixture(scope="module")
def arrays():
    from phantomjam.stage0 import s1_data
    from phantomjam.stage1.data import load_arrays
    if not s1_data.PAIRS.exists():
        pytest.skip("pairs.parquet missing")
    return load_arrays()


CFG = dict(model="mlp", weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
           rollout_segments=32)


def test_penalty_weight_zero_bit_identical_to_stage1(arrays):
    from phantomjam.stage1.train import train_one as t1
    from phantomjam.stage2.train import train_one as t2
    a = t1(arrays["ACC-max"], {k: v for k, v in CFG.items() if k not in ("model",)}, 3)
    for extra in ({}, {"penalty_kind": "cf", "penalty_weight": 0.0}, {"penalty_kind": "sign", "penalty_weight": 0.0}):
        b = t2(arrays["ACC-max"], {**CFG, **extra}, 3)
        assert all(np.array_equal(a["params"][k], b["params"][k]) for k in KEYS), extra
        assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]


@pytest.mark.parametrize("extra", [dict(penalty_kind="cf", penalty_weight=1.0), dict(penalty_kind="sign", penalty_weight=0.5),
                                   dict(model="gru", history_len=5, hidden=8), dict(model="lstm", history_len=5, hidden=8)])
def test_train_deterministic_and_penalty_changes_params(arrays, extra):
    from phantomjam.stage2.train import train_one
    cfg = {**CFG, **extra}
    a = train_one(arrays["ACC-max"], cfg, 4)
    b = train_one(arrays["ACC-max"], cfg, 4)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in a["params"])
    assert all(np.isfinite(h["val_total"]) for h in a["history"])
    if "penalty_kind" in extra:
        c = train_one(arrays["ACC-max"], {**CFG}, 4)
        assert any(not np.array_equal(a["params"][k], c["params"][k]) for k in KEYS)


@pytest.mark.parametrize("extra", [dict(model="gru", history_len=5, hidden=8), dict(model="lstm", history_len=5, hidden=8)])
def test_save_roundtrip_manifest(arrays, tmp_path, extra):
    from phantomjam.stage2.train import run_and_save, run_dir
    entry = {"id": "t", **CFG, **extra, "max_epochs": 1}
    man = run_and_save(entry, "ACC-max", 1, arrays["ACC-max"], tmp_path, "sha")
    assert "stage5" in man["code_sha256"] and man["n_params"] == man["model_meta"]["n_params"]
    z = np.load(run_dir(tmp_path, "t", "ACC-max", 1) / "params.npz")
    model, params = registry.model_from_npz5(z, np.float32)
    assert model.kind == extra["model"] and model.L == 5 and model.hidden == 8
    b = model.bound(params)
    st = b.init_state({"hist": np.zeros((2, 4, 3), np.float32) + 5})
    a, _ = b.step(st, np.zeros((2, 3), np.float32) + 5)
    assert a.shape == (2,) and np.isfinite(a).all()


def test_zz_write_log():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "gradcheck_log.json").write_text(json.dumps(LOG, indent=1), encoding="utf-8")
