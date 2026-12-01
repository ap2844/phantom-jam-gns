"""Stage 1 engine tests: gradients (float64), clamp, Adam, clipping, init, equality with Stage 0 / Subhi."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

import phantomjam.stage0  # noqa: E402,F401
from phantomjam.stage1 import data as D  # noqa: E402
from phantomjam.stage1.losses import acc_loss, rollout_loss, validation_losses  # noqa: E402
from phantomjam.stage1.nets import KEYS, AccNet, N_PARAMS, params_from_subhi_state  # noqa: E402
from phantomjam.stage1.optim import Adam, clip_grad_norm, global_norm  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "stage1"
GC_LOG = {}


def _net(variant, seed=0, scale=1.0):
    """Float64 net with well-conditioned (non-tiny-gradient) random parameters so that central FD is accurate."""
    net = AccNet(variant, [20.0, 0.0, 12.0], [5.0, 1.0, 3.0], np.float64)
    p = net.init_params(seed)
    r = np.random.default_rng(seed + 100)
    for k in ("W1", "W2", "W3"):
        fan = p[k].shape[1]
        u = r.uniform(0.05, 1.0, p[k].shape) / np.sqrt(fan) * scale
        p[k] = np.log(np.expm1(u)) if variant == "monotone" else (2 * u - 1.0 / np.sqrt(fan) * scale)
    for k in ("b1", "b2", "b3"):
        p[k] = r.normal(0, 0.3, p[k].shape)
    return net, p


def _segments(n=6, horizon=12, seed=1):
    rng = np.random.default_rng(seed)
    T = horizon + 1
    vl = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    xl = 100 + np.cumsum(vl * 0.1, 0)
    v = 12 + np.cumsum(rng.normal(0, 0.15, (T, n)), 0)
    x = 80 + np.cumsum(v * 0.1, 0) + rng.normal(0, 0.5, (1, n))
    return np.stack([x, v, xl, vl]).astype(np.float64)


def _fd(fun, params, geff_keys, coords, eps=1e-6):
    out = {}
    for k in geff_keys:
        p = params[k]
        flat = p.reshape(-1)
        fd = []
        for i in coords[k]:
            old = flat[i]
            flat[i] = old + eps
            lp = fun(params)
            flat[i] = old - eps
            lm = fun(params)
            flat[i] = old
            fd.append((lp - lm) / (2 * eps))
        out[k] = np.array(fd)
    return out


def _check(variant, which, scale=1.0):
    net, params = _net(variant, 3, scale)
    rng = np.random.default_rng(5)
    if which == "acc":
        X = np.stack([rng.normal(20, 5, 40), rng.normal(0, 1, 40), rng.normal(12, 3, 40)], 1)
        y = rng.normal(0, 1, 40)

        def fun(p):
            return acc_loss(net, net.effective(p), X, y)

        def grad(p):
            g = net.zeros_like_params()
            acc_loss(net, net.effective(p), X, y, g)
            return net.param_grads(p, g)
    else:
        seg = _segments()

        lstd = np.array([0.5, 1.0, 0.3])      # loss scales (small -> larger, well-conditioned loss)

        def fun(p):
            return rollout_loss(net, net.effective(p), seg, lstd, 0.1, 12, 4)

        def grad(p):
            g = net.zeros_like_params()
            rollout_loss(net, net.effective(p), seg, lstd, 0.1, 12, 4, g)
            return net.param_grads(p, g)

    g = grad(params)
    coords = {k: (np.arange(params[k].size) if k != "W2" else rng.choice(params[k].size, 400, replace=False))
              for k in KEYS}
    fd = _fd(fun, params, KEYS, coords, eps=1e-5)
    errs = {}
    for k in KEYS:
        a, b = g[k].reshape(-1)[coords[k]], fd[k]
        errs[k] = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-300))
    allg = np.concatenate([g[k].reshape(-1)[coords[k]] for k in KEYS])
    allf = np.concatenate([fd[k] for k in KEYS])
    overall = float(np.linalg.norm(allg - allf) / (np.linalg.norm(allg) + np.linalg.norm(allf)))
    GC_LOG[f"{variant}/{which}"] = {"overall_rel_err": overall, "per_tensor": errs,
                                    "grad_norm": float(np.linalg.norm(allg))}
    assert np.linalg.norm(allg) > 1e-6
    assert overall < 1e-5, errs
    assert max(errs.values()) < 1e-5, errs


@pytest.mark.parametrize("variant", ["monotone", "unconstrained"])
def test_gradcheck_acc(variant):
    _check(variant, "acc")


@pytest.mark.parametrize("variant", ["monotone", "unconstrained"])
def test_gradcheck_rollout(variant):
    _check(variant, "rollout")


@pytest.mark.parametrize("variant", ["monotone", "unconstrained"])
def test_gradcheck_rollout_larger_params(variant):
    _check(variant, "rollout", scale=3.0 if variant == "unconstrained" else 1.0)


def test_write_gradcheck_log():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "gradcheck_log.json").write_text(json.dumps(GC_LOG, indent=2))


def test_param_count_and_init():
    for variant in ("monotone", "unconstrained"):
        net = AccNet(variant, [0, 0, 0], [1, 1, 1], np.float32)
        p = net.init_params(7)
        assert sum(v.size for v in p.values()) == N_PARAMS == 4481
        assert all(v.dtype == np.float32 for v in p.values())
        eff = net.effective(p)
        for k, fan in (("W1", 3), ("W2", 64), ("W3", 64)):
            if variant == "monotone":
                assert eff[k].min() >= 0 and eff[k].max() <= 1 / fan * 1.0001
                assert abs(eff[k].mean() - 0.5 / fan) < 0.1 / fan
            else:
                assert np.abs(p[k]).max() <= 1 / np.sqrt(fan) + 1e-7
                assert p[k].min() < 0 < p[k].max()
        if variant == "monotone":
            assert all(np.all(p[b] == 0) for b in ("b1", "b2", "b3"))
        else:
            assert np.abs(p["b2"]).max() <= 1 / 8 + 1e-7 and np.abs(p["b2"]).max() > 0.05
    # same seed -> same draws; different seed differs
    a = AccNet("monotone", [0, 0, 0], [1, 1, 1]).init_params(1)
    b = AccNet("monotone", [0, 0, 0], [1, 1, 1]).init_params(1)
    c = AccNet("monotone", [0, 0, 0], [1, 1, 1]).init_params(2)
    assert all(np.array_equal(a[k], b[k]) for k in KEYS) and not np.array_equal(a["W2"], c["W2"])


def test_softplus_stable():
    from phantomjam.stage1.nets import softplus
    x = np.array([-1000.0, -30.0, 0.0, 30.0, 1000.0], dtype=np.float32)
    y = softplus(x)
    assert np.all(np.isfinite(y)) and y[0] == 0 and y[-1] == 1000 and abs(y[2] - np.log(2)) < 1e-6


def test_clamp_boundary():
    """u = v + dt*a >= 0 passes the gradient (torch convention); u < 0 gives zero gradient."""
    net = AccNet("unconstrained", [0, 0, 0], [1, 1, 1], np.float64)
    params = {k: np.zeros(s) for k, s in {"W1": (64, 3), "b1": (64,), "W2": (64, 64), "b2": (64,),
                                           "W3": (1, 64), "b3": (1,)}.items()}
    # one transition, dt=0.5, v0=1, true next speed 3 -> error nonzero
    seg = np.zeros((4, 2, 1))
    seg[1, 0, 0], seg[1, 1, 0] = 1.0, 3.0
    seg[2, :, 0] = (10.0, 11.0)
    seg[3, :, 0] = (1.0, 1.0)
    res = {}
    for b3, label in ((-2.0, "boundary u==0"), (-2.5, "below u<0"), (-1.0, "above u>0")):
        params["b3"] = np.array([b3])
        g = net.zeros_like_params()
        rollout_loss(net, net.effective(params), seg, net.std, 0.5, 1, 0, g)
        res[label] = float(g["b3"][0])
    assert res["boundary u==0"] != 0.0
    assert res["above u>0"] != 0.0
    assert res["below u<0"] == 0.0


def test_adam_hand_calc():
    lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
    p = {"W1": np.array([1.0, -2.0])}
    opt = Adam(p, lr=lr)
    gs = [np.array([0.5, -0.25]), np.array([0.1, 0.3])]
    ref = np.array([1.0, -2.0])
    m = np.zeros(2)
    v = np.zeros(2)
    for t, g in enumerate(gs, 1):
        opt.step(p, {"W1": g})
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        ref = ref - lr * mh / (np.sqrt(vh) + eps)
    np.testing.assert_allclose(p["W1"], ref, rtol=1e-9)
    # explicit first step: p - lr * sign(g) approx
    p2 = {"W1": np.array([1.0])}
    Adam(p2, lr=1e-2).step(p2, {"W1": np.array([0.5])})
    assert abs(p2["W1"][0] - (1.0 - 1e-2 * 0.5 / (0.5 + 1e-8 * 1))) < 1e-12


def test_clip_norm():
    g = {"a": np.array([3.0, 0.0]), "b": np.array([[0.0, 4.0]])}      # norm 5
    n = clip_grad_norm(g, 10.0)
    assert n == 5.0 and g["a"][0] == 3.0                              # untouched
    n = clip_grad_norm(g, 1.0)
    assert n == 5.0
    np.testing.assert_allclose(g["a"][0], 3.0 / (5.0 + 1e-6), rtol=1e-12)
    np.testing.assert_allclose(global_norm(g), 5.0 / (5.0 + 1e-6), rtol=1e-12)


# ------------------------------------------------------------------ equality with Stage 0 / Subhi checkpoints
@pytest.fixture(scope="module")
def ckpts():
    from phantomjam.stage0.common import CKPT_DIR
    from phantomjam.stage0.ptload import load_pt
    if not CKPT_DIR.exists():
        pytest.skip("Subhi checkpoints not present")
    return {(c, s): load_pt(CKPT_DIR / f"{c}_seed_{s}.pt") for c in ("human", "ACC-min", "ACC-max") for s in range(5)}


@pytest.fixture(scope="module")
def arrays():
    from phantomjam.stage1.data import load_arrays
    from phantomjam.stage0 import s1_data
    if not s1_data.PAIRS.exists():
        pytest.skip("pairs.parquet missing")
    return load_arrays()


def test_forward_equals_stage0(ckpts):
    from phantomjam.stage0.nets import MonotoneNet
    rng = np.random.default_rng(0)
    for (c, s), ck in ckpts.items():
        st = ck["model_state_dict"]
        ref = MonotoneNet(st)
        net = AccNet("monotone", st["input_mean"], st["input_std"], np.float32)
        eff = net.effective(params_from_subhi_state(st))
        x = np.stack([rng.uniform(1, 40, 500), rng.normal(0, 1.5, 500), rng.uniform(0, 25, 500)], 1).astype(np.float32)
        a, b = net.forward(eff, x), ref(x)
        assert np.max(np.abs(a - b)) < 2e-5 * max(1.0, np.max(np.abs(b))), (c, s)
        # float64 path agrees tighter
        ref64 = MonotoneNet(st, dtype=np.float64)
        net64 = AccNet("monotone", st["input_mean"], st["input_std"], np.float64)
        eff64 = net64.effective(params_from_subhi_state(st, np.float64))
        assert np.max(np.abs(net64.forward(eff64, x.astype(np.float64)) - ref64(x.astype(np.float64)))) < 1e-10


def test_subhi_val_loss_recomputed_by_stage1_code(ckpts, arrays):
    """acc_val + 1.0*rollout_val through stage1 losses vs stored best_validation_loss (weights 1.0/1.0)."""
    worst = 0.0
    rows = {}
    for (c, s), ck in ckpts.items():
        st = ck["model_state_dict"]
        arr = arrays[c]
        net = AccNet("monotone", ck["input_mean"], ck["input_std"], np.float32)
        eff = net.effective(params_from_subhi_state(st))
        acc, roll = validation_losses(net, eff, arr.Xv, arr.yv, arr.val_segments(81, 256), ck["input_std"])
        tot = acc + roll
        rel = abs(tot - float(ck["best_validation_loss"])) / abs(float(ck["best_validation_loss"]))
        rows[f"{c}_seed{s}"] = {"stage1_total": tot, "stored": float(ck["best_validation_loss"]), "rel_err": rel}
        worst = max(worst, rel)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "subhi_valloss_recompute.json").write_text(json.dumps({"max_rel_err": worst, "rows": rows}, indent=2))
    assert worst < 1e-5, worst


def test_data_helpers_match_stage0(arrays):
    from phantomjam.stage0 import subhi_data as sd
    arr = arrays["ACC-max"]
    ref = sd.make_rollout_chunks(arr.train_frame)
    mine = arr.train_chunks(81)
    assert len(ref) == len(mine) and all(np.array_equal(a, b) for a, b in zip(ref, mine))
    rv = sd.fixed_validation_segments(sd.make_rollout_chunks(arr.val_frame), 256)
    assert np.array_equal(D.to_layout(rv), arr.val_segments(81, 256))
    # sampling in the same rng order as Subhi's sample_rollout_segments
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    segs = []
    for _ in range(20):
        ch = ref[r1.integers(0, len(ref))]
        st = r1.integers(0, len(ch) - 80)
        segs.append(ch[st:st + 81])
    mine_s = D.sample_segments(mine, 20, r2, 81)
    assert np.array_equal(mine_s, D.to_layout(np.stack(segs)))


def test_determinism(arrays):
    from phantomjam.stage1.train import train_one
    cfg = dict(weights="monotone", rollout_weight=1.0, max_epochs=2, patience=10, steps_per_epoch=4,
               rollout_segments=32)
    a = train_one(arrays["ACC-max"], cfg, 7)
    b = train_one(arrays["ACC-max"], cfg, 7)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in KEYS)
    assert [h["val_total"] for h in a["history"]] == [h["val_total"] for h in b["history"]]
    c = train_one(arrays["ACC-max"], cfg, 8)
    assert not np.array_equal(a["params"]["W2"], c["params"]["W2"])


def test_training_reduces_loss(arrays):
    from phantomjam.stage1.train import train_one
    for variant in ("monotone", "unconstrained"):
        cfg = dict(weights=variant, rollout_weight=1.0, max_epochs=3, patience=10, steps_per_epoch=40,
                   rollout_segments=64)
        r = train_one(arrays["ACC-max"], cfg, 0)
        h = r["history"]
        assert h[-1]["val_total"] < h[0]["val_total"] or r["best_val"] < h[0]["val_total"]
        assert np.isfinite([x["val_total"] for x in h]).all()
