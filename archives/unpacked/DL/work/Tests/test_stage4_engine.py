"""Stage 4: event loss (float64 FD gradient checks, tau -> 0 equivalence with canonical replay), trainer identity,
CV fold construction. Run: cd work; $env:PYTHONPATH='Src'; ..\\.venv\\Scripts\\python.exe -m pytest Tests/test_stage4_engine.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.replay_np import replay_events
from phantomjam.stage1 import data as D1
from phantomjam.stage1 import train as T1
from phantomjam.stage1.nets import AccNet, BoundNet
from phantomjam.stage4 import event_loss as EL
from phantomjam.stage4 import folds as F
from phantomjam.stage4 import train as T4

LOG = Path(__file__).resolve().parents[1] / "Results" / "stage4" / "gradcheck_log.json"
_LOG = {}


def _save_log():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(_LOG, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def inputs():
    return F.load_inputs()


def _fd_check(net, params, batch, tau, n_per=6, eps=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    eff = net.effective(params)
    geff = net.zeros_like_params()
    r0 = EL.event_loss(net, eff, batch, tau, geff, 1.0)
    assert r0["n_clamped"] == 0, "FD check needs unclamped D_hat (straight-through gradient otherwise)"
    g = net.param_grads(params, geff)
    worst, overall = 0.0, 0.0
    num = den = 0.0
    for k, arr in params.items():
        flat = arr.reshape(-1)
        idx = rng.choice(flat.size, size=min(n_per, flat.size), replace=False)
        errs, scale = [], np.abs(g[k]).max() + 1e-12
        for i in idx:
            old = flat[i]
            flat[i] = old + eps
            lp = EL.event_loss(net, net.effective(params), batch, tau)["loss"]
            flat[i] = old - eps
            lm = EL.event_loss(net, net.effective(params), batch, tau)["loss"]
            flat[i] = old
            fd = (lp - lm) / (2 * eps)
            an = g[k].reshape(-1)[i]
            errs.append(abs(fd - an))
            num += (fd - an) ** 2
            den += fd ** 2
        worst = max(worst, max(errs) / scale)
    return worst, float(np.sqrt(num / max(den, 1e-30)))


def _synthetic_batch(dtype=np.float64):
    """2 events, 70-sample windows, leader speed dips, kf = 10; D, lead_depth arbitrary."""
    L, n = 70, 2
    t = np.arange(L) * 0.1
    VL = np.empty((L, n), dtype)
    VL[:, 0] = 15 - 5 * np.exp(-((t - 3.5) / 1.2) ** 2)
    VL[:, 1] = 12 - 3 * np.exp(-((t - 4.0) / 1.5) ** 2)
    v0 = np.array([15.0, 12.0], dtype)
    gap0 = np.array([20.0, 25.0], dtype)
    XL = 100 + np.cumsum(VL, axis=0) * 0.1
    meta = pd.DataFrame({"event_id": ["a", "b"], "pair_id": [1, 2], "run_id": ["r", "r"], "split": ["train"] * 2,
                         "window_start": [0.0, 0.0], "search_end": [6.9, 6.9]})
    return EL.EventBatch("ACC-min", np.dtype(dtype), meta, XL.astype(dtype), VL, XL[0] - gap0, v0,
                         np.array([L, L]), np.array([10, 10]), np.array([5.0, 3.0]), np.array([1.1, 0.9]), [], None)


def _net(variant="unconstrained", seed=0):
    net = AccNet(variant, [30.0, 0.0, 15.0], [10.0, 2.0, 5.0], np.float64)
    p = {k: v.astype(np.float64) for k, v in net.init_params(seed).items()}
    return net, p


@pytest.mark.parametrize("variant", ["unconstrained", "monotone"])
@pytest.mark.parametrize("tau", [0.05, 0.0])
def test_fd_synthetic(variant, tau):
    net, p = _net(variant)
    b = _synthetic_batch()
    worst, rel = _fd_check(net, p, b, tau)
    _LOG[f"synthetic_{variant}_tau{tau}"] = {"max_rel_err_per_tensor": worst, "global_rel_err": rel}
    _save_log()
    assert worst < 1e-5 and rel < 1e-5, (worst, rel)


def test_fd_real_events(inputs):
    pairs, events, _ = inputs
    ev = events[(events.split == "train") & (events.controller_type == "human") & events.scored.astype(bool)
                & events.D.notna()].iloc[[0, 5]]
    b = EL.build_event_batch(pairs, ev, "human", np.float64)
    assert len(b) == 2
    net, p = _net()
    worst, rel = _fd_check(net, p, b, 0.05, n_per=5)
    _LOG["real_2_events_human_tau0.05"] = {"max_rel_err_per_tensor": worst, "global_rel_err": rel,
                                           "n_steps": int(b.XL.shape[0] - 1)}
    _save_log()
    assert worst < 1e-5 and rel < 1e-5, (worst, rel)


def test_recorded_trajectory_reproduces_event_D(inputs):
    """The index sets (start window [0,kf), search [kf,len)) applied to the RECORDED speed give the table D."""
    pairs, events, _ = inputs
    dev = events[events.split.isin(["train", "val", "test"]) & events.scored.astype(bool) & events.D.notna()]
    worst = 0.0
    for c in F.sd.CONTROLLER_TYPES:
        b = EL.build_event_batch(pairs, dev, c, np.float64)
        start, _, low_hard, _ = EL.depth_terms(b.V_rec, b, 0.0)
        worst = max(worst, np.abs((start - low_hard) / b.lead_depth - b.D).max())
    _LOG["recorded_D_identity_max_abs_err"] = worst
    _save_log()
    assert worst < 1e-5


def test_tau_to_zero_matches_canonical_replay(inputs):
    pairs, events, _ = inputs
    ev = events[events.split.isin(["train", "val"])]
    res = {}
    for c in ("human", "ACC-min", "ACC-max"):
        rows = ev[ev.controller_type == c].iloc[:24].reset_index(drop=True)
        b = EL.build_event_batch(pairs, rows, c, np.float64)
        net, p = _net(seed=3)
        eff = net.effective(p)
        bn = BoundNet(net, p)
        canon = replay_events(lambda x, cc: bn(x), pairs, rows, dtype=np.float64)
        ref = b.meta.merge(canon, on=["event_id", "pair_id"])
        for tau, tol in ((0.0, 1e-9), (1e-4, 1e-3)):
            o = EL.event_loss(net, eff, b, tau, detail=True)
            err = float(np.abs(o["D_hat_soft"] - ref.D_hat.to_numpy()).max())
            res[f"{c}_tau{tau}"] = err
            assert err < tol, (c, tau, err)
    _LOG["tau_to_0_max_abs_err_vs_stage0_replay_float64"] = res
    _save_log()


def test_floor_counts_and_determinism(inputs):
    net, p = _net()
    b = _synthetic_batch()
    eff = net.effective(p)
    r1 = EL.event_loss(net, eff, b, 0.05, floor=1e9, detail=True)       # everything clamped
    assert r1["n_clamped"] == 2
    g1, g2 = net.zeros_like_params(), net.zeros_like_params()
    a = EL.event_loss(net, eff, b, 0.05, g1, 1.0)
    c = EL.event_loss(net, eff, b, 0.05, g2, 1.0)
    assert a["loss"] == c["loss"] and all(np.array_equal(g1[k], g2[k]) for k in g1)
    s = b.subset([1])
    assert len(s) == 1 and s.XL.shape[1] == 1


# ------------------------------------------------------------------ trainer
SMALL = dict(weights="unconstrained", rollout_weight=1.0, max_epochs=2, patience=5, steps_per_epoch=4,
             batch_size=256, rollout_segments=16)


@pytest.fixture(scope="module")
def accmax(inputs):
    pairs, events, frame = inputs
    arr = F.to_arrays(F.prepare_fold_data(frame, "ACC-max"))
    ev = events[events.controller_type == "ACC-max"]
    tr = EL.build_event_batch(pairs, ev[ev.split == "train"], "ACC-max")
    va = EL.build_event_batch(pairs, ev[ev.split == "val"], "ACC-max")
    return arr, tr, va


def test_lambda0_bit_identical_to_stage1(accmax):
    arr, tr, va = accmax
    assert len(tr) == 12 and len(va) == 0
    r1 = T1.train_one(arr, {**SMALL, "id": "x"}, 3)
    r4 = T4.train_one(arr, {**SMALL, "id": "x", "lambda_D": 0.0}, 3, events=tr, val_events=va)
    for k in r1["params"]:
        assert np.array_equal(r1["params"][k], r4["params"][k]), k
    assert r1["best_epoch"] == r4["best_epoch"]
    assert [h["val_total"] for h in r1["history"]] == [h["val_total"] for h in r4["history"]]


def test_event_loss_changes_training_and_is_deterministic(accmax):
    arr, tr, _ = accmax
    cfg = {**SMALL, "id": "x", "lambda_D": 1.0, "event_every": 2, "event_batch": 5}
    a = T4.train_one(arr, cfg, 3, events=tr)
    b = T4.train_one(arr, cfg, 3, events=tr)
    base = T1.train_one(arr, {**SMALL, "id": "x"}, 3)
    assert all(np.array_equal(a["params"][k], b["params"][k]) for k in a["params"])
    assert any(not np.array_equal(a["params"][k], base["params"][k]) for k in a["params"])
    assert np.isfinite(a["history"][0]["train_event_step"]) and a["event_loss_active"]


def test_no_events_turns_event_loss_off(accmax):
    arr, _, _ = accmax
    r = T4.train_one(arr, {**SMALL, "id": "x", "lambda_D": 1.0}, 3, events=None)
    base = T1.train_one(arr, {**SMALL, "id": "x"}, 3)
    assert not r["event_loss_active"]
    assert all(np.array_equal(r["params"][k], base["params"][k]) for k in base["params"])


# ------------------------------------------------------------------ CV folds
def test_cv_folds_cover_dev_and_isolate_held_out(inputs):
    pairs, events, frame = inputs
    folds = F.build_folds(events, frame)
    dev = events[events.split.isin(["train", "val"])]
    held_all = []
    kinds = {}
    for f in folds:
        kinds[f["fold_id"]] = f["kind"]
        for s in f["subs"]:
            d = F.prepare_fold_data(frame, f["controller"], s["drop_run"], s["drop_spans"], s["val_run"])
            h = F.held_rows(events, f, s)
            held_all.append(h)
            # no test rows anywhere in the fit
            assert not (d.train["_base_split"] == "test").any() and not (d.validation["_base_split"] == "test").any()
            assert set(d.train._base_split) <= {"train"}
            if s["held_run"]:                                     # run-level: no row of the held-out run
                assert not (d.train.run_id.astype(str) == s["held_run"]).any()
                assert not (d.validation.run_id.astype(str) == s["held_run"]).any()
            else:                                                 # blocked: no chunk overlapping the held-out event
                span = s["drop_spans"][0]
                for part in (d.train,) + ((d.validation,) if "LEAK" not in d.validation_source else ()):
                    g = part[part.run_id.astype(str) == span[0]].groupby("chunk_id", observed=True).t.agg(["min", "max"])
                    assert not ((g["min"] <= span[2]) & (g["max"] >= span[1])).any()
            tr, va = F.sub_event_sets(pairs, events, f["controller"], s)
            ids = set(h.event_id.astype(str))
            assert not ids & set(tr.meta.event_id) and not ids & set(va.meta.event_id)
            assert set(tr.meta.split) <= {"train"} and set(va.meta.split) <= {"val"}
            assert len(d.train) > 0 and len(d.validation) > 0
    H = pd.concat(held_all)
    assert len(H) == len(dev) and not H.duplicated(["event_id", "pair_id"]).any()
    assert int(F.valid_mask(H).sum()) == 150
    assert kinds["2019-07-04_platoon3"] == "event_block" and kinds["2019-07-04_platoon4"] == "event_block"
    assert kinds["2019-07-04_platoon8"] == "run" and len(folds) == 7


def test_fold_without_options_equals_stage1_data(inputs):
    pairs, _, frame = inputs
    ds = F.sd.build_datasets(pairs)
    for c, d0 in ds.items():
        d = F.prepare_fold_data(frame, c)
        assert d.train.index.equals(d0.train.index) and d.validation.index.equals(d0.validation.index)
        assert np.array_equal(d.input_mean, d0.input_mean) and np.array_equal(d.input_std, d0.input_std)


def test_platoon8_validation_recarved(inputs):
    _, events, frame = inputs
    f = next(x for x in F.build_folds(events, frame) if x["fold_id"].endswith("platoon8"))
    s = f["subs"][0]
    assert s["val_run"] == "2019-07-05_platoon2"
    d = F.prepare_fold_data(frame, "ACC-min", s["drop_run"], s["drop_spans"], s["val_run"])
    assert set(d.validation.run_id.astype(str)) == {"2019-07-05_platoon2"}
    assert not (d.train.index.isin(d.validation.index)).any() and not d.train.index.isin(d.buffer.index).any()

