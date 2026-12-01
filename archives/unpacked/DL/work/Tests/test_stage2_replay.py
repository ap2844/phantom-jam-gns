"""Stateful canonical replay: equivalence with Stage 0, cold-start policies, no future leak."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

import phantomjam.stage0  # noqa: E402,F401
from phantomjam.stage0.replay_np import replay_events  # noqa: E402
from phantomjam.stage2.nets import HistModel, LagModel  # noqa: E402
from phantomjam.stage2.replay_state import (StatefulSystem, build_prehistory, policy_counts,  # noqa: E402
                                            replay_events_stateful, wrap_memoryless)

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "stage2"
DT = 0.1
MEAN, STD = np.array([20.0, 0.0, 12.0], np.float32), np.array([5.0, 1.0, 3.0], np.float32)


def make_world(n=200, ws=3.0, seed=0, types=("human", "ACC-min")):
    rng = np.random.default_rng(seed)
    t = np.round(np.arange(n) * DT, 1)
    vl = 20 + np.cumsum(rng.normal(0, 0.05, n))
    xl = 100.0 + np.concatenate([[0.0], np.cumsum(DT * (vl[1:] + vl[:-1]) / 2)])
    frames = []
    for pos in (2, 3):
        v = 19 + np.cumsum(rng.normal(0, 0.05, n))
        x = 70.0 + np.concatenate([[0.0], np.cumsum(DT * (v[1:] + v[:-1]) / 2)])
        a = rng.normal(0, 0.3, n)
        frames.append(pd.DataFrame({"run_id": "r", "position": pos, "t": t, "v_lead": vl, "x_lead": xl, "v": v,
                                    "gap": xl - x, "dv": vl - v, "x": x, "a": a}))
    pairs = pd.concat(frames, ignore_index=True)
    ev = pd.DataFrame({"event_id": ["e1", "e1"], "pair_id": [2, 3], "run_id": "r", "position": [2, 3],
                       "controller_type": list(types), "window_start": ws, "foll_search_end": float(t[-1]),
                       "t_fall": ws + 5.0, "t_arr3": ws + 10.0, "lead_depth": 2.0, "split": ["train", "test"]})
    return pairs, ev, t


def _systems(L=4):
    def mk(types=("human", "ACC-min", "ACC-max")):
        nets = {}
        for i, tname in enumerate(types):
            h = HistModel(MEAN, STD, np.float32, L=L, hidden=8)
            p = h.init_params(i)
            nets[tname] = h.bound(p)
        return StatefulSystem(nets)

    def mklag():
        nets = {}
        for i, tname in enumerate(("human", "ACC-min", "ACC-max")):
            m = LagModel("unconstrained", MEAN, STD, np.float32)
            p = m.init_params(i)
            p["rho"] = np.array([-0.3], np.float32)
            nets[tname] = m.bound(p)
        return StatefulSystem(nets)
    return mk(), mklag()


def test_memoryless_wrap_identical_synthetic():
    pairs, ev, _ = make_world()

    class N:
        def __call__(self, x):
            return (0.3 * x[:, 1] - 0.01 * (x[:, 2] - 15.0) + 0.002 * (x[:, 0] - 30)).astype(np.float32)

    class Sys:
        types = ("human", "ACC-min", "ACC-max")

        def __init__(self):
            self.nets = {t: N() for t in self.types}

        def __call__(self, x, c):
            return self.nets["human"](x)
    s = Sys()
    a = replay_events(s, pairs, ev)
    b = replay_events_stateful(wrap_memoryless(s), pairs, ev)
    for col in ("D_hat", "speed_rmse", "gap_rmse"):
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy(), equal_nan=True)
    assert (a.failed == b.failed).all()


def test_stateful_history_replay_matches_manual_stepping():
    pairs, ev, t = make_world(ws=3.0)
    hs, _ = _systems(L=4)
    pred, traj = replay_events_stateful(hs, pairs, ev, return_trajectories=True)
    assert not pred.failed.any()
    # manual single-event loop (event 0 = human, position 2) with the same float32 arithmetic
    f = pairs[(pairs.position == 2)].sort_values("t")
    net = hs.nets["human"]
    j = int(np.argmin(abs(f.t.to_numpy() - 3.0)))
    hist = f[["gap", "dv", "v"]].to_numpy(np.float32)
    buf = hist[j - 3:j][None]
    v = np.float32(f.v.iloc[j])
    x = np.float32(f.x_lead.iloc[j] - f.gap.iloc[j])
    xl, vl = f.x_lead.to_numpy(np.float32)[j:], f.v_lead.to_numpy(np.float32)[j:]
    vs = [v]
    st = net.init_state({"hist": buf.astype(np.float32)})
    for k in range(len(xl) - 1):
        xin = np.array([[xl[k] - x, vl[k] - v, v]], np.float32)
        a, st = net.step(st, xin)
        v = np.maximum(v + np.float32(DT) * a[0], np.float32(0))
        x = np.float32(x + np.float32(DT) * v)
        vs.append(v)
    assert np.allclose(np.array(vs, np.float32), traj[0]["predicted_v"], atol=1e-6, rtol=0)
    assert pred.prehist_avail.tolist() == [3, 3] and set(pred.a_prev_source) == {"prev"}


def test_cold_start_policies():
    for ws, exp_avail, exp_src in ((0.0, 0, "a_at_start"), (0.2, 2, "prev"), (3.0, 30, "prev")):
        pairs, ev, _ = make_world(ws=ws)
        pre = build_prehistory(pairs, ev, 11)           # L = 11 -> 10 prehistory samples
        assert pre["n_avail"].tolist() == [min(exp_avail, 10)] * 2
        f = pairs[pairs.position == 2].sort_values("t")
        g = f[["gap", "dv", "v"]].to_numpy()
        j = int(round(ws / DT))
        m = min(exp_avail, 10)
        if m == 0:
            assert np.allclose(pre["hist"][0], g[j])                       # pads with the window_start sample
            assert pre["a_src"][0] == 1 and pre["a_prev"][0] == f.a.iloc[j]
        else:
            assert np.allclose(pre["hist"][0, -m:], g[j - m:j])
            assert np.allclose(pre["hist"][0, :10 - m], g[j - m])          # repeats the earliest available sample
            assert pre["a_src"][0] == 0 and pre["a_prev"][0] == f.a.iloc[j - 1]
        assert pre["a_start"][0] == f.a.iloc[j]
        pc = policy_counts(pairs, ev, L=11)
        assert pc.events.sum() == 2
    # a gap in the recorded grid truncates the available prehistory
    pairs, ev, _ = make_world(ws=3.0)
    pairs = pairs[~((pairs.t > 2.45) & (pairs.t < 2.55))]                  # drop sample t = 2.5
    pre = build_prehistory(pairs, ev, 11)
    assert pre["n_avail"].tolist() == [4, 4]                               # samples 2.6 .. 2.9
    pc = policy_counts(pairs, ev, L=11)
    assert pc.hist_padded.sum() == 2


def test_no_future_leak_in_replay():
    pairs, ev, t = make_world(ws=3.0, seed=3)
    hs, ls = _systems(L=5)
    base = {k: replay_events_stateful(s, pairs, ev, return_trajectories=True) for k, s in (("h", hs), ("l", ls))}
    p2 = pairs.copy()
    after = (p2.t > 3.0 + 1e-6)
    rng = np.random.default_rng(1)
    for col in ("v", "gap", "dv", "x", "a"):
        p2.loc[after, col] = p2.loc[after, col] + rng.normal(5, 3, after.sum())
    # NOTE: v/gap/x at window_start itself are the (permissible) initial condition and are left untouched.
    for key, s in (("h", hs), ("l", ls)):
        pr, tr = replay_events_stateful(s, p2, ev, return_trajectories=True)
        assert np.array_equal(pr.D_hat.to_numpy(), base[key][0].D_hat.to_numpy())
        assert tr[0]["predicted_v"] == base[key][1][0]["predicted_v"]
        assert not np.allclose(pr.speed_rmse, base[key][0].speed_rmse)    # scoring (not the model) sees the change
    pre1, pre2 = build_prehistory(pairs, ev, 11), build_prehistory(p2, ev, 11)
    for k in ("hist", "a_prev", "a_start", "n_avail"):
        assert np.array_equal(pre1[k], pre2[k])
    # sanity: perturbing PRE-window recorded samples does change a history/lag prediction (the state is used)
    p3 = pairs.copy()
    before = (p3.t < 3.0 - 1e-6) & (p3.t > 2.4)
    p3.loc[before, "v"] = p3.loc[before, "v"] + 4.0
    p3.loc[before, "a"] = p3.loc[before, "a"] + 4.0
    for key, s in (("h", hs), ("l", ls)):
        pr, _ = replay_events_stateful(s, p3, ev, return_trajectories=True)
        assert not np.array_equal(pr.D_hat.to_numpy(), base[key][0].D_hat.to_numpy())


def test_failure_retention_and_stage0_columns():
    pairs, ev, _ = make_world(ws=3.0)
    ev.loc[1, "window_start"] = 3.05
    hs, _ = _systems(L=4)
    pred = replay_events_stateful(hs, pairs, ev)
    assert len(pred) == 2 and pred.loc[1, "failed"] and "boundary" in pred.loc[1, "failure_reason"]
    assert pred.loc[1, "prehist_avail"] == -1 and not pred.loc[0, "failed"]


# ------------------------------------------------------------------ real data
@pytest.fixture(scope="module")
def real():
    from phantomjam.stage0 import s1_data
    from phantomjam.stage0.common import CKPT_DIR
    if not s1_data.PAIRS.exists() or not CKPT_DIR.exists():
        pytest.skip("data/checkpoints missing")
    return pd.read_parquet(s1_data.PAIRS), pd.read_parquet(s1_data.EVENTS).reset_index(drop=True)


def test_subhi_seed0_wrapped_identical_to_stage0(real):
    from phantomjam.stage0.common import CKPT_DIR, TYPES
    from phantomjam.stage0.nets import MonotoneNet, SubhiSystem
    from phantomjam.stage0.ptload import load_pt
    pairs, events = real
    sysm = SubhiSystem({c: MonotoneNet(load_pt(CKPT_DIR / f"{c}_seed_0.pt")["model_state_dict"]) for c in TYPES})
    a = replay_events(sysm, pairs, events)
    b = replay_events_stateful(wrap_memoryless(sysm), pairs, events)
    d = np.abs(a.D_hat.to_numpy() - b.D_hat.to_numpy())
    assert np.array_equal(np.isnan(a.D_hat.to_numpy()), np.isnan(b.D_hat.to_numpy()))
    assert np.nanmax(d) == 0.0
    for col in ("failed", "non_positive_gap", "still_falling", "failure_reason"):
        assert (a[col] == b[col]).all()
    for col in ("speed_rmse", "gap_rmse"):
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy(), equal_nan=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "stateful_vs_stage0_replay.json").write_text(json.dumps(
        {"events": int(len(a)), "max_abs_dDhat": float(np.nanmax(d)), "n_failed_stage0": int(a.failed.sum())}, indent=1))


def test_cold_start_counts_real_data(real):
    pairs, events = real
    out = {}
    for L in (10, 30):
        pc = policy_counts(pairs, events, L=L)
        out[f"L{L}"] = pc.to_dict("records")
        pc_dev = pc[pc.split.isin(["train", "val"])].sum(numeric_only=True)
        out[f"L{L}_dev_total"] = {k: int(v) for k, v in pc_dev.items() if k != "hist_L"}
        assert pc.events.sum() == len(events) - int((~build_prehistory(pairs, events, L)["ok"]).sum())
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cold_start_counts.json").write_text(json.dumps(out, indent=1))


