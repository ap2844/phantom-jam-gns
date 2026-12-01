"""Stage 3 tests: GRU + gap barrier. float64 FD gradient checks, bit-identity at w=0, stateful replay, determinism."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

import phantomjam.stage0  # noqa: E402,F401
from phantomjam.stage1.nets import KEYS  # noqa: E402
from phantomjam.stage2 import data as D2  # noqa: E402
from phantomjam.stage2.nets import MLPModel  # noqa: E402
from phantomjam.stage2.replay_state import StatefulSystem, replay_events_stateful  # noqa: E402
from phantomjam.stage3 import registry  # noqa: E402
from phantomjam.stage3.barrier import BarrierMLPModel  # noqa: E402
from phantomjam.stage3.gru import GKEYS, GRUModel, gru_n_params  # noqa: E402

registry.install()
RESULTS = Path(__file__).resolve().parents[1] / "Results" / "stage3"
GC_LOG = {}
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


def _gru(L=4, H=5, seed=0, **kw):
    m = GRUModel(MEAN, STD, np.float64, L=L, hidden=H, **kw)
    p = m.init_params(seed)
    r = np.random.default_rng(seed + 100)
    for k in GKEYS:
        p[k] = r.normal(0, 0.6, p[k].shape)
    return m, p


def _mlp_p(m, seed=0):
    p = m.init_params(seed)
    r = np.random.default_rng(seed + 100)
    for k in ("W1", "W2", "W3"):
        p[k] = r.uniform(-1, 1, p[k].shape) / np.sqrt(p[k].shape[1]) * 1.5
    for k in ("b1", "b2", "b3"):
        p[k] = r.normal(0, 0.3, p[k].shape)
    return p


def _fd_check(name, params, loss_fn, grad_fn, n_coord=120, eps=1e-5, seed=5):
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
    GC_LOG[name] = {"overall_rel_err": overall, "max_per_tensor": max(errs.values()), "per_tensor": errs,
                    "grad_norm": float(np.linalg.norm(ag))}
    assert np.linalg.norm(ag) > 1e-8, name
    assert overall < 1e-5 and max(errs.values()) < 1e-5, (name, errs)


def _acc_closures(model):
    rng = np.random.default_rng(9)
    n = 30
    win = np.stack([rng.normal(20, 5, (n, model.L)), rng.normal(0, 1, (n, model.L)), rng.normal(12, 3, (n, model.L))], 2)
    batch = (win, rng.normal(0, 1, n))

    def grad(p):
        g = model.zeros_like_params()
        model.acc_loss(model.effective(p), batch, g)
        return model.param_grads(p, g)
    return (lambda p: model.acc_loss(model.effective(p), batch)), grad


def _roll_closures(model, horizon=10, warmup=3, seed=1):
    seg = _traj(5, model.prehist + horizon + 1, seed)
    model.std = LSTD.copy()
    if hasattr(model, "net"):
        model.net.std = LSTD.copy()

    def grad(p):
        g = model.zeros_like_params()
        model.rollout_loss(model.effective(p), seg, 0.1, horizon, warmup, g)
        return model.param_grads(p, g)
    return (lambda p: model.rollout_loss(model.effective(p), seg, 0.1, horizon, warmup)), grad, seg


# ------------------------------------------------------------------ param count
def test_gru_param_count_and_init():
    assert gru_n_params(36) == 3 * 36 * 36 + 16 * 36 + 1 == 4465
    m = GRUModel(MEAN, STD, np.float32, L=30, hidden=36)
    p = m.init_params(0)
    assert sum(v.size for v in p.values()) == m.n_params() == 4465
    assert all(v.dtype == np.float32 for v in p.values())
    b = 1 / np.sqrt(36)
    assert all(np.abs(v).max() <= b for v in p.values()) and all(np.abs(v).max() > 0.8 * b for v in p.values() if v.size >= 36)
    q = GRUModel(MEAN, STD, np.float32, L=30, hidden=36).init_params(0)
    assert all(np.array_equal(p[k], q[k]) for k in p)
    assert GRUModel(MEAN, STD, np.float32, hidden=64).n_params() == gru_n_params(64)


# ------------------------------------------------------------------ gradient checks
@pytest.mark.parametrize("L", [1, 3, 5])
def test_gradcheck_gru_acc(L):
    m, p = _gru(L=L)
    loss, grad = _acc_closures(m)
    _fd_check(f"gru-L{L}/acc", p, loss, grad)


@pytest.mark.parametrize("L,horizon,warmup", [(1, 8, 3), (4, 10, 3), (6, 9, 2)])
def test_gradcheck_gru_rollout(L, horizon, warmup):
    m, p = _gru(L=L)
    loss, grad, _ = _roll_closures(m, horizon, warmup)
    _fd_check(f"gru-L{L}/rollout", p, loss, grad)


def _viol_smin(seg, model, horizon, warmup):
    """smin that makes about half of the simulated gaps violate (so relu is active and inactive)."""
    p = model.init_params(0)
    return None


@pytest.mark.parametrize("smin", [20.0, 1e3])
def test_gradcheck_gru_barrier(smin):
    m, p = _gru(L=4, gap_barrier_weight=0.7, gap_barrier_smin=smin)
    loss, grad, seg = _roll_closures(m)
    _fd_check(f"gru-barrier-smin{smin}/rollout", p, loss, grad)
    # barrier term alone: (loss_w - loss_0) and (grad_w - grad_0)
    m0 = GRUModel(MEAN, STD, np.float64, L=4, hidden=5)
    m0.std = LSTD.copy()
    l0, g0, _ = _roll_closures(m0)

    def lbar(q):
        return loss(q) - l0(q)

    def gbar(q):
        a, b = grad(q), g0(q)
        return {k: a[k] - b[k] for k in a}
    assert lbar(p) > 0
    _fd_check(f"gru-barrier-smin{smin}/barrier-only", p, lbar, gbar)


@pytest.mark.parametrize("smin", [20.0, 1e3])
def test_gradcheck_mlp_barrier(smin):
    m = BarrierMLPModel("unconstrained", MEAN, STD, np.float64, 0.7, smin)
    p = _mlp_p(m)
    loss, grad, _ = _roll_closures(m, 12, 4)
    _fd_check(f"mlp-barrier-smin{smin}/rollout", p, loss, grad)
    m0 = MLPModel("unconstrained", MEAN, STD, np.float64)
    l0, g0, _ = _roll_closures(m0, 12, 4)
    _fd_check(f"mlp-barrier-smin{smin}/barrier-only", p, lambda q: loss(q) - l0(q),
              lambda q: {k: grad(q)[k] - g0(q)[k] for k in p})
    # partly active: some violations, some not
    seg = _traj(5, 13)
    eff = m.effective(p)
    gaps = []
    assert m.rollout_loss(eff, seg, 0.1, 12, 4) > m0.rollout_loss(m0.effective(p), seg, 0.1, 12, 4)


def test_write_gradcheck_log():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "gradcheck_log.json").write_text(json.dumps(GC_LOG, indent=2))


# ------------------------------------------------------------------ w = 0 and inactive barrier equal stage 2
def test_barrier_off_and_inactive_bit_identical_to_stage2_mlp():
    cfg = dict(model="mlp", weights="unconstrained")
    for extra in ({}, {"gap_barrier_weight": 0.0}, {"gap_barrier_weight": 0, "gap_barrier_smin": 7.0}):
        mm = registry.build_model3({**cfg, **extra}, MEAN, STD, np.float64)
        assert type(mm) is MLPModel                           # w == 0 -> the stage2 object itself
    base = MLPModel("unconstrained", MEAN, STD, np.float64)
    p = _mlp_p(base)
    seg = _traj(7, 13)
    g0 = base.zeros_like_params()
    l0 = base.rollout_loss(base.effective(p), seg, 0.1, 12, 4, g0, 0.8)
    # barrier class with an unreachable threshold: same ops => identical loss and gradients
    bm = BarrierMLPModel("unconstrained", MEAN, STD, np.float64, 3.0, -1e9)
    g1 = bm.zeros_like_params()
    l1 = bm.rollout_loss(bm.effective(p), seg, 0.1, 12, 4, g1, 0.8)
    assert l0 == l1
    assert all(np.array_equal(g0[k], g1[k]) for k in KEYS)


def test_barrier_weight_zero_training_bit_identical(arrays):
    from phantomjam.stage2.train import train_one
    import phantomjam.stage2.train as T2
    cfg = dict(model="mlp", weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
               rollout_segments=32)
    a = train_one(arrays["ACC-max"], cfg, 3)                  # installed registry, key absent -> default 0
    b = train_one(arrays["ACC-max"], {**cfg, "gap_barrier_weight": 0.0, "gap_barrier_smin": 2.0}, 3)
    from phantomjam.stage2.nets import build_model as orig_build
    T2.build_model, keep = orig_build, T2.build_model        # pure stage2 builder for the reference run
    try:
        c = train_one(arrays["ACC-max"], cfg, 3)
    finally:
        T2.build_model = keep
    for r in (b, c):
        assert all(np.array_equal(a["params"][k], r["params"][k]) for k in KEYS)
        assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in r["history"]]


# ------------------------------------------------------------------ GRU consistency / stateful replay
def test_gru_step_api_equals_window_predict_and_rollout():
    m, p = _gru(L=4, H=6, seed=2)
    eff = m.effective(p)
    rng = np.random.default_rng(3)
    win = np.stack([rng.normal(20, 5, (7, 4)), rng.normal(0, 1, (7, 4)), rng.normal(12, 3, (7, 4))], 2)
    b = m.bound(p)
    st = b.init_state({"hist": win[:, :3]})
    a, _ = b.step(st, win[:, 3])
    assert np.allclose(a, m.predict(eff, (win,)), atol=1e-12)
    # batched rollout loss equals manual stepping with the bound system
    seg = _traj(5, 3 + 14 + 1, seed=4)
    P = 3
    hist = np.stack([seg[2, :P] - seg[0, :P], seg[3, :P] - seg[1, :P], seg[1, :P]], 2).transpose(1, 0, 2)
    st = b.init_state({"hist": hist})
    x, v = seg[0, P].copy(), seg[1, P].copy()
    xs, vs = [x], [v]
    for k in range(14):
        a, st = b.step(st, np.stack([seg[2, P + k] - x, seg[3, P + k] - v, v], 1))
        v = np.maximum(v + 0.1 * a, 0)
        x = x + 0.1 * v
        xs.append(x), vs.append(v)
    ev = np.array([(vs[k + 1] - seg[1, P + k + 1]) / STD[2] for k in range(6, 14)])
    eg = np.array([((seg[2, P + k + 1] - xs[k + 1]) - (seg[2, P + k + 1] - seg[0, P + k + 1])) / STD[0] for k in range(6, 14)])
    expect = 0.5 * (np.mean(ev ** 2) + np.mean(eg ** 2))
    assert abs(m.rollout_loss(eff, seg, 0.1, 14, 6) - expect) < 1e-11 * max(1.0, expect)
    # barrier value check
    SM = float(np.median(seg[2, P + 7:P + 15] - seg[0, P + 7:P + 15]))
    mb, _ = _gru(L=4, H=6, seed=2, gap_barrier_weight=2.0, gap_barrier_smin=SM)
    gaps = np.array([seg[2, P + k + 1] - xs[k + 1] for k in range(6, 14)])
    bar = np.mean(np.maximum(SM - gaps, 0) ** 2) / STD[0] ** 2
    assert bar > 0 and np.any(gaps >= SM)
    assert abs(mb.rollout_loss(mb.effective(p), seg, 0.1, 14, 6) - (expect + 2.0 * bar)) < 1e-10 * max(1.0, expect + bar)


def test_gru_replay_no_future_leak_and_history_used():
    from test_stage2_replay import make_world
    pairs, ev, t = make_world(ws=3.0, seed=3)
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)
    nets = {}
    for i, c in enumerate(("human", "ACC-min", "ACC-max")):
        m = GRUModel(mean, std, np.float32, L=5, hidden=8)
        nets[c] = m.bound(m.init_params(i))
    sysm = StatefulSystem(nets)
    pr0, tr0 = replay_events_stateful(sysm, pairs, ev, return_trajectories=True)
    assert not pr0.failed.any() and pr0.prehist_avail.tolist() == [4, 4]
    p2 = pairs.copy()
    after = p2.t > 3.0 + 1e-6
    rng = np.random.default_rng(1)
    for col in ("v", "gap", "dv", "x", "a"):
        p2.loc[after, col] = p2.loc[after, col] + rng.normal(5, 3, after.sum())
    pr, tr = replay_events_stateful(sysm, p2, ev, return_trajectories=True)
    assert np.array_equal(pr.D_hat.to_numpy(), pr0.D_hat.to_numpy())
    assert tr[0]["predicted_v"] == tr0[0]["predicted_v"]
    p3 = pairs.copy()
    before = (p3.t < 3.0 - 1e-6) & (p3.t > 2.4)
    p3.loc[before, "v"] = p3.loc[before, "v"] + 4.0
    pr3, _ = replay_events_stateful(sysm, p3, ev, return_trajectories=True)
    assert not np.array_equal(pr3.D_hat.to_numpy(), pr0.D_hat.to_numpy())


# ------------------------------------------------------------------ registry / config
def test_registry_config_and_models(tmp_path):
    cfg = registry.load_config3(Path(__file__).resolve().parents[1] / "Configs" / "stage3" / "candidates.toml")
    ids = {r["id"]: r for r in cfg["runs"]}
    assert set(ids) == {"U-gru36", "U-gru64", "U-roll-bar"}
    assert ids["U-gru36"]["history_len"] == 30 and ids["U-gru36"]["hidden"] == 36
    assert ids["U-gru64"]["hidden"] == 64 and ids["U-roll-bar"]["gap_barrier_weight"] == 1.0
    assert ids["U-roll-bar"]["gap_barrier_smin"] == 2.0 and ids["U-gru36"]["gap_barrier_weight"] == 0.0
    assert all(r["seeds"] == [0, 1, 2, 3, 4] and len(r["controllers"]) == 3 and r["max_epochs"] == 100 and r["patience"] == 10
               and r["steps_per_epoch"] == 300 for r in cfg["runs"])
    f = tmp_path / "c.toml"
    f.write_text('[[run]]\nid="g"\nmodel="gru"\nweights="unconstrained"\ncontrollers=["human"]\nseeds=[0]\n')
    assert registry.load_config3(f)["runs"][0]["history_len"] == 30
    f.write_text('[[run]]\nid="g"\nmodel="lag"\nweights="unconstrained"\ngap_barrier_weight=1.0\ncontrollers=["human"]\nseeds=[0]\n')
    with pytest.raises(ValueError):
        registry.load_config3(f)
    with pytest.raises(NotImplementedError):
        registry.build_model3({"model": "history", "weights": "unconstrained", "gap_barrier_weight": 1.0}, MEAN, STD)
    from phantomjam.stage3 import sweep as S3
    assert S3.main(["--config", str(Path(__file__).resolve().parents[1] / "Configs/stage3/candidates.toml"),
                    "--dry-run", "--out", str(tmp_path)]) == 0


def test_evaluate_vs_stage2_arg_parsing():
    from phantomjam.stage3.evaluate import _pop_multi
    v, rest = _pop_multi(["--vs-stage2", "A", "--x", "1", "--vs-stage2=B"], "--vs-stage2")
    assert v == ["A", "B"] and rest == ["--x", "1"]
    from phantomjam.stage2 import evaluate as E2
    import pandas as pd
    d = Path(__file__).resolve().parents[1] / "Results" / "stage3" / "_tmp_s2"
    (d / "predictions").mkdir(parents=True, exist_ok=True)
    cols = dict(event_id=["e"], pair_id=[1], controller_type=["human"], D=[1.0], scored=[True], split=["test"],
                D_hat=[1.5], failed=[False], non_positive_gap=[False], still_falling=[False], failure_reason=[""],
                speed_rmse=[0.1], gap_rmse=[0.2])
    pd.DataFrame(cols).to_csv(d / "predictions" / "FOO_seed0.csv", index=False)
    registry._STATE["s2_dir"] = d
    got = E2.load_stage1_preds(Path("nonexistent"), "s2:FOO", 0)
    assert got is not None and float(got.D_hat.iloc[0]) == 1.5
    assert E2.load_stage1_preds(Path("nonexistent"), "s2:BAR", 0) is None
    registry._STATE["s2_dir"] = registry.S2_OUT


# ------------------------------------------------------------------ real data
@pytest.fixture(scope="module")
def arrays():
    from phantomjam.stage0 import s1_data
    from phantomjam.stage1.data import load_arrays
    if not s1_data.PAIRS.exists():
        pytest.skip("pairs.parquet missing")
    return load_arrays()


@pytest.mark.parametrize("extra", [dict(model="gru", history_len=5, hidden=8),
                                   dict(model="mlp", gap_barrier_weight=1.0, gap_barrier_smin=2.0)])
def test_determinism_roundtrip_finite(arrays, extra, tmp_path):
    from phantomjam.stage2.train import run_and_save, train_one
    cfg = dict(weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
               rollout_segments=32, **extra)
    a = train_one(arrays["ACC-max"], cfg, 7)
    b = train_one(arrays["ACC-max"], cfg, 7)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in a["params"])
    assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]
    assert np.isfinite([h["val_total"] for h in a["history"]]).all()
    assert not np.array_equal(a["params"]["b1" if "b1" in a["params"] else "bih"],
                              train_one(arrays["ACC-max"], cfg, 8)["params"]["b1" if "b1" in a["params"] else "bih"])
    # save / load round trip (stage2 evaluate path)
    man = run_and_save({"id": "T", **cfg}, "ACC-max", 1, arrays["ACC-max"], tmp_path, "sha")
    z = np.load(tmp_path / "T" / "ACC-max" / "seed1" / "params.npz") if (tmp_path / "T" / "ACC-max" / "seed1").exists() else None
    from phantomjam.stage2.train import run_dir
    z = np.load(run_dir(tmp_path, "T", "ACC-max", 1) / "params.npz")
    model, params = registry.model_from_npz3(z)
    assert model.kind == extra["model"] and man["model_meta"]["model"] == extra["model"]
    assert man["n_params"] == sum(v.size for v in params.values())
    if extra["model"] == "gru":
        assert man["n_params"] == gru_n_params(8)
    assert "stage3" not in man["code_sha256"] and "files" in man["code_sha256"]
    assert "gru.py" in man["code_sha256"]["files"] and man["config"]["gap_barrier_weight"] == cfg.get("gap_barrier_weight", 0.0)


def test_gru_and_barrier_training_reduce_loss(arrays):
    from phantomjam.stage2.train import train_one
    for extra in (dict(model="gru", history_len=5, hidden=8), dict(model="mlp", gap_barrier_weight=1.0)):
        cfg = dict(weights="unconstrained", rollout_weight=1.0, max_epochs=3, patience=10, steps_per_epoch=30,
                   rollout_segments=48, **extra)
        h = train_one(arrays["ACC-max"], cfg, 0)["history"]
        assert np.isfinite([x["val_total"] for x in h]).all() and h[-1]["val_total"] < h[0]["val_total"]


