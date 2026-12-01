"""Stage 6 tests: per-(type, vehicle) data integrity, V-emb float64 FD gradient check, replay lookup equivalence,
determinism, V-ft parent loading, bit-identity of train_mlp with stage1 train_one, CV fold slot integrity."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import s1_data, subhi_data as sd
from phantomjam.stage0.common import TYPES
from phantomjam.stage0.nets import SubhiSystem
from phantomjam.stage0.replay_np import replay_events
from phantomjam.stage1 import data as D
from phantomjam.stage1 import train as T1
from phantomjam.stage1.evaluate import load_net
from phantomjam.stage6 import common as C
from phantomjam.stage6 import emb as E
from phantomjam.stage6 import models as M
from phantomjam.stage6 import train as T6

WORK = Path(__file__).resolve().parents[1]
S1 = WORK / "Results" / "stage1" / "runs" / "U-roll"
TINY = dict(max_epochs=2, patience=2, steps_per_epoch=3, batch_size=64, rollout_segments=8)


@pytest.fixture(scope="module")
def pairs():
    return pd.read_parquet(s1_data.PAIRS)


@pytest.fixture(scope="module")
def events():
    return pd.read_parquet(s1_data.EVENTS).reset_index(drop=True)


@pytest.fixture(scope="module")
def arrs(pairs):
    return D.load_arrays(pairs)


# ------------------------------------------------------------------ data integrity
def test_every_slot_nonempty_and_no_test_rows(pairs, arrs):
    ds = sd.build_datasets(pairs)
    tab = C.slot_counts(arrs)
    assert len(tab) == 12
    assert (tab[["train_rows", "val_rows", "train_rollout_chunks", "val_rollout_chunks"]] > 0).all().all(), tab
    for c, a in arrs.items():
        test_idx = set(ds[c].test.index)
        assert not (set(a.train_frame.index) | set(a.val_frame.index)) & test_idx
        assert not set(a.train_frame.index) & set(a.val_frame.index)
        assert tab[tab.controller == c].train_rows.sum() == len(a.train_frame)
        assert tab[tab.controller == c].val_rows.sum() == len(a.val_frame)
        for v in C.VEHICLES:
            av = C.vehicle_arrays(a, v, "vehicle")
            assert set(av.train_frame.follower_vehicle.astype(str)) == {v}
            assert set(av.val_frame.follower_vehicle.astype(str)) == {v}
            assert not set(av.train_frame.index) & test_idx
            np.testing.assert_allclose(av.mean, av.train_frame[D.INPUT_COLUMNS].to_numpy(np.float64).mean(0), rtol=1e-6)
            at = C.vehicle_arrays(a, v, "type")
            np.testing.assert_array_equal(at.mean, a.mean)
            assert len(av.val_segments(81, 256)) > 0


def test_event_vehicle_matches_pair_table(pairs, events):
    m = pairs.groupby(["run_id", "position"], observed=True).follower_vehicle.agg(["first", "nunique"]).reset_index()
    assert (m["nunique"] == 1).all()
    x = events.merge(m, on=["run_id", "position"])
    assert (x["first"].astype(str) == x.follower_vehicle.astype(str)).all() and len(x) == len(events)


def test_vehicle_chunks_equal_stage1_chunks(arrs):
    for c in TYPES:
        for fr in (arrs[c].train_frame, arrs[c].val_frame):
            ch, veh = C.vehicle_chunks(fr, 81)
            ref = D.make_chunks(fr, 81)
            assert len(ch) == len(ref) == len(veh)
            assert all(np.array_equal(a, b) for a, b in zip(ch, ref))
    rng1, rng2 = np.random.default_rng(3), np.random.default_rng(3)
    ch, veh = C.vehicle_chunks(arrs["ACC-min"].train_frame, 81)
    s1 = D.sample_segments(ch, 16, rng1, 81)
    s2, sv = C.sample_segments_v(ch, veh, 16, rng2, 81)
    np.testing.assert_array_equal(s1, s2)
    assert set(sv.tolist()) <= {0, 1, 2, 3}


# ------------------------------------------------------------------ V-emb gradients (float64 finite differences)
def test_emb_gradient_fd_float64():
    rng = np.random.default_rng(0)
    mean, std = np.array([25.0, 0.0, 15.0]), np.array([8.0, 1.0, 4.0])
    net = E.EmbNet(mean, std, np.float64)
    params = {k: v * 1.5 for k, v in net.init_params(1).items()}
    assert sum(v.size for v in params.values()) == E.N_PARAMS == 4737
    H, W, n = 14, 5, 6
    v = 15 + np.cumsum(rng.normal(0, 0.2, (H + 1, n)), 0)
    vl = v + rng.normal(0, 0.5, (H + 1, n))
    x = np.cumsum(0.1 * v, 0)
    xl = x + 25 + np.cumsum(0.1 * (vl - v), 0)
    seg = np.stack([x, v, xl, vl])
    sveh = np.array([0, 1, 2, 3, 1, 0])
    X = np.stack([rng.uniform(10, 40, 40), rng.normal(0, 1, 40), rng.uniform(5, 25, 40)], 1)
    xveh, y = rng.integers(0, 4, 40), rng.normal(0, 0.5, 40)

    def total(p, geff=None):
        eff = net.effective(p)
        a = E.acc_loss(net, eff, X, xveh, y, geff)
        r = E.rollout_loss(net, eff, seg, sveh, std, 0.1, H, W, geff, scale=1.3)
        return a + 1.3 * r

    geff = net.zeros_like_params()
    total(params, geff)
    grads = net.param_grads(params, geff)
    # acc gradient was accumulated with scale 1 and rollout with 1.3 => total() = acc + 1.3*roll matches
    eps = 1e-6
    worst = 0.0
    for k in E.KEYS:
        d = rng.normal(size=params[k].shape)
        pp = {kk: vv.copy() for kk, vv in params.items()}
        pm = {kk: vv.copy() for kk, vv in params.items()}
        pp[k] = pp[k] + eps * d
        pm[k] = pm[k] - eps * d
        fd = (total(pp) - total(pm)) / (2 * eps)
        an = float(np.sum(grads[k] * d))
        worst = max(worst, abs(fd - an) / max(abs(fd), abs(an), 1e-8))
    assert worst < 1e-5, worst


def test_emb_vehicle_input_matters():
    net = E.EmbNet([25, 0, 15], [8, 1, 4], np.float64)
    p = net.init_params(2)
    eff = net.effective(p)
    X = np.array([[20.0, 0.1, 12.0]] * 4)
    a = net.forward(eff, X, np.arange(4))
    assert len(set(np.round(a, 12))) == 4


# ------------------------------------------------------------------ replay lookup
def _uroll_nets(seed=0):
    if not all((S1 / f"{c}_seed{seed}" / "params.npz").exists() for c in TYPES):
        pytest.skip("Stage-1 U-roll fits not present")
    return {c: load_net(S1 / f"{c}_seed{seed}") for c in TYPES}


def test_class_lookup_reaches_the_right_vehicle(pairs, events):
    sub = events.iloc[::6].reset_index(drop=True)
    seen = []

    def probe(x, c):
        seen.append(np.asarray(c).copy())
        return np.zeros(len(x), np.float32)

    good, cls = C.event_classes(pairs, sub)
    assert len(good) == len(sub)
    exp = [C.class_index(r.controller_type, r.follower_vehicle) for r in sub.itertuples()]
    assert list(cls) == exp
    C.replay_vehicle(probe, pairs, sub)
    assert len(seen) and all(np.array_equal(s, cls) for s in seen)
    assert len(set(exp)) > 6                                       # many (type, vehicle) classes exercised


def test_lookup_equivalent_to_stage1_when_slots_share_type_nets(pairs, events):
    nets = _uroll_nets()
    ref = replay_events(SubhiSystem(nets), pairs, events)
    new = C.replay_vehicle(M.type_shared_system(nets), pairs, events)
    assert list(ref.event_id) == list(new.event_id)
    np.testing.assert_array_equal(ref.D_hat.to_numpy(float), new.D_hat.to_numpy(float))     # exact (NaN == NaN)
    for col in ("failed", "non_positive_gap", "still_falling", "speed_rmse", "gap_rmse"):
        np.testing.assert_array_equal(ref[col].to_numpy(), new[col].to_numpy())


def test_distinct_slots_change_only_their_vehicle(pairs, events):
    nets = _uroll_nets()
    slots = {(c, v): nets[c] for c in TYPES for v in C.VEHICLES}
    slots[("ACC-min", "BMW(X5)")] = nets["human"]                  # a different net only for ACC-min / BMW
    ref = C.replay_vehicle(M.type_shared_system(nets), pairs, events)
    new = C.replay_vehicle(C.ClassSystem(slots), pairs, events)
    hit = ((events.controller_type == "ACC-min") & (events.follower_vehicle == "BMW(X5)")).to_numpy()
    same = np.isclose(ref.D_hat.to_numpy(float), new.D_hat.to_numpy(float), equal_nan=True, rtol=0, atol=0)
    assert same[~hit].all() and (~same[hit]).any()


# ------------------------------------------------------------------ determinism / parent / bit-identity
def test_training_determinism(arrs):
    a = C.vehicle_arrays(arrs["human"], "BMW(X5)")
    r1, r2 = T6.train_mlp(a, TINY, 5), T6.train_mlp(a, TINY, 5)
    assert all(np.array_equal(r1["params"][k], r2["params"][k]) for k in r1["params"])
    e1, e2 = T6.train_emb(arrs["human"], TINY, 5), T6.train_emb(arrs["human"], TINY, 5)
    assert all(np.array_equal(e1["params"][k], e2["params"][k]) for k in e1["params"])
    assert e1["params"]["W1"].shape == (64, 7)
    e3 = T6.train_emb(arrs["human"], TINY, 6)
    assert not np.array_equal(e1["params"]["W1"], e3["params"]["W1"])


def test_train_mlp_equals_stage1_train_one(arrs):
    a = arrs["human"]
    r6 = T6.train_mlp(a, {**TINY, "weights": "unconstrained"}, 3)
    r1 = T1.train_one(a, {**TINY, "weights": "unconstrained"}, 3)
    assert all(np.array_equal(r6["params"][k], r1["params"][k]) for k in r1["params"])
    assert r6["best_epoch"] == r1["best_epoch"]


def test_vft_loads_parent_exactly_and_lr0_keeps_it(arrs, tmp_path):
    pdir = S1 / "human_seed0"
    if not (pdir / "params.npz").exists():
        pytest.skip("Stage-1 U-roll fits not present")
    z0 = {k: v.copy() for k, v in np.load(pdir / "params.npz").items()}
    entry = {**T6.DEFAULTS, **TINY, "id": "V-ft-test", "model": "v-ft", "lr": 0.0, "include_parent": True}
    res, used, extra = T6.fit_slot(entry, "human", "Tesla(Model3)", 0, arrs["human"], parent_dir=pdir)
    assert res["history"][0]["epoch"] == 0 and res["best_epoch"] == 0
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        np.testing.assert_array_equal(res["params"][k], z0[k])
    np.testing.assert_array_equal(used.mean, z0["input_mean"])           # parent's type-level normalisation kept
    np.testing.assert_array_equal(used.std, z0["input_std"])
    assert len(used.Xtr) == int((arrs["human"].train_frame.follower_vehicle.astype(str) == "Tesla(Model3)").sum())
    # a real fine-tune step moves the weights; the parent file is untouched
    entry2 = {**entry, "lr": 3e-3}
    res2, _, _ = T6.fit_slot(entry2, "human", "Tesla(Model3)", 0, arrs["human"], parent_dir=pdir)
    z1 = np.load(pdir / "params.npz")
    assert all(np.array_equal(z1[k], z0[k]) for k in ("W1", "W2", "W3"))
    if res2["best_epoch"] > 0:
        assert not np.array_equal(res2["params"]["W2"], z0["W2"])
    # save / reload round trip
    d = tmp_path / "slot"
    T6.save_run(d, entry, "human", "Tesla(Model3)", 0, used, res, 0.0, "x", extra)
    assert T6.is_complete(d)
    bn = M.load_mlp(d)
    pbn = load_net(pdir)
    x = np.array([[20.0, 0.2, 10.0], [8.0, -1.0, 5.0]], np.float32)
    np.testing.assert_array_equal(bn(x), pbn(x))


def test_emb_slot_save_load_roundtrip(arrs, tmp_path):
    entry = {**T6.DEFAULTS, **TINY, "id": "V-emb-test", "model": "v-emb"}
    res, used, extra = T6.fit_slot(entry, "human", None, 0, arrs["human"])
    d = tmp_path / "emb"
    man = T6.save_run(d, entry, "human", None, 0, used, res, 0.0, "x", extra)
    assert man["n_params"] == 4737
    slot = M.load_emb(d)
    x = np.array([[20.0, 0.2, 10.0]] * 4, np.float32)
    a = slot(x, np.arange(4))
    assert np.isfinite(a).all() and len(set(a.tolist())) == 4
    sysm = M.build_system(entry, {"human": slot})
    out = sysm(x, np.arange(4))                                     # human classes 0..3
    np.testing.assert_array_equal(out, a)


# ------------------------------------------------------------------ CV fold slots
def test_cv_fold_slots_nonempty():
    from phantomjam.stage4 import folds as F
    from phantomjam.stage6 import cv as CV
    pairs, events, frame = F.load_inputs()
    folds = F.build_folds(events, frame)
    t = CV.fold_vehicle_table(frame, folds)
    assert len(t) == 4 * sum(len(f["subs"]) for f in folds)
    assert (t[["train_rows", "val_rows", "train_rollout_chunks", "val_rollout_chunks"]] > 0).all().all(), t
