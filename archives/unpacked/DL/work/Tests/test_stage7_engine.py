"""Stage 7 tests: U-ft with lr 0 reproduces the parent exactly; U-ft data = union of the 4 vehicle subsets (no test rows);
tiny end-to-end smoke (full fits, all CV folds, evaluate) in tmp dirs."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import s1_data, subhi_data as sd
from phantomjam.stage1 import data as D
from phantomjam.stage4 import folds as F
from phantomjam.stage6 import common as C
from phantomjam.stage6 import train as T6
from phantomjam.stage7 import common as C7
from phantomjam.stage7 import cv as CV
from phantomjam.stage7 import evaluate as EV
from phantomjam.stage7 import sweep as SW

WORK = Path(__file__).resolve().parents[1]
S1 = WORK / "Results" / "stage1" / "runs" / "U-roll"
pytestmark = pytest.mark.skipif(not S1.exists() or not (WORK / "Results" / "stage4" / "cv" / "runs" / "U-roll").exists(),
                                reason="Stage-1/4 U-roll results not present")
TINY_CFG = dict(max_epochs=2, patience=2, steps_per_epoch=3, batch_size=64, rollout_segments=8)


@pytest.fixture(scope="module")
def arrs():
    return D.load_arrays(pd.read_parquet(s1_data.PAIRS))


def test_config_defaults_match_vft():
    cfg = C7.load_config(WORK / "Configs" / "stage7" / "controls.toml")
    v = {r["id"]: r for r in cfg["runs"]}
    for k in ("lr", "max_epochs", "patience", "include_parent", "batch_size", "rollout_segments", "horizon", "warmup", "grad_clip"):
        assert v["U-ft"][k] == v["U-ft-x4"][k]
    assert v["U-ft"]["lr"] == 3e-4 and v["U-ft"]["max_epochs"] == 30 and v["U-ft"]["patience"] == 5
    assert v["U-ft"]["steps_per_epoch"] == 300 and v["U-ft-x4"]["steps_per_epoch"] == 1200
    assert v["U-ft"]["seeds"] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("controller", ["human", "ACC-max"])
def test_lr0_reproduces_parent(arrs, controller):
    entry = {**C7.DEFAULTS, "id": "t", **TINY_CFG, "lr": 0.0, "include_parent": True}
    res, used, extra = C7.fit_u(entry, controller, 0, arrs[controller], S1 / f"{controller}_seed0")
    z = np.load(S1 / f"{controller}_seed0" / "params.npz")
    assert res["best_epoch"] == 0
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        assert np.array_equal(res["params"][k], z[k].astype(np.float32)), k
    assert np.array_equal(used.mean, z["input_mean"]) and np.array_equal(used.std, z["input_std"])
    assert extra["gradient_steps_run"] == res["epochs_run"] * 3


def test_fit_does_not_mutate_cached_arrays(arrs):
    m0 = arrs["human"].mean.copy()
    entry = {**C7.DEFAULTS, "id": "t", **TINY_CFG, "max_epochs": 1}
    C7.fit_u(entry, "human", 0, arrs["human"], S1 / "human_seed0")
    assert np.array_equal(arrs["human"].mean, m0)


def test_data_is_union_of_vehicle_subsets_no_test(arrs):
    ds = sd.build_datasets(pd.read_parquet(s1_data.PAIRS))
    for c, a in arrs.items():
        tr, va = set(), set()
        n_tr = n_va = 0
        for v in C.VEHICLES:
            av = C.vehicle_arrays(a, v, "type")
            tr |= set(av.train_frame.index)
            va |= set(av.val_frame.index)
            n_tr += len(av.Xtr)
            n_va += len(av.Xv)
        assert tr == set(a.train_frame.index) and va == set(a.val_frame.index)
        assert n_tr == len(a.Xtr) and n_va == len(a.Xv)           # disjoint union
        assert not (tr | va) & set(ds[c].test.index)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("s7")
    cfgp = d / "tiny.toml"
    cfgp.write_text("""
[defaults]
max_epochs = 1
patience = 1
steps_per_epoch = 2
rollout_segments = 16
batch_size = 256
seeds = [0]
[[run]]
id = "U-ft"
model = "u-ft"
[[run]]
id = "U-ft-x4"
model = "u-ft"
steps_per_epoch = 8
[cv]
configs = ["U-ft", "U-ft-x4"]
""", encoding="utf-8")
    cfg = SW.load_config(cfgp)
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    tasks = SW.task_list(cfg["runs"])
    assert len(tasks) == 6
    for r, c, s in tasks:
        name, status, *_ = SW._work((r, c, s, str(d), sha, str(C7.S1_OUT)))
        assert status == "ok", (name, status)
    pairs, events, frame = F.load_inputs()
    folds = F.build_folds(events, frame)
    ctasks = CV.cv_tasks(cfg, folds)
    for r, f, sub, s in ctasks:
        name, status, *_ = CV._work((r, f, sub, s, str(d), sha, str(C7.S4_CV)))
        assert status == "ok", (name, status)
    EV.main(["--config", str(cfgp), "--out", str(d), "--n-boot", "20", "--n-boot-paired", "20"])
    return d, cfg, ctasks


def test_smoke_outputs(smoke):
    d, cfg, ctasks = smoke
    for r, c, s in SW.task_list(cfg["runs"]):
        assert T6.is_complete(T6.run_dir(d, r["id"], SW.run_name(c, s)))
    assert all(CV.task_dir(d, *t).exists() for t in ctasks)
    s = pd.read_csv(d / "summary.csv")
    for cid in ("U-ft", "U-ft-x4"):
        assert set(s[s.config_id == cid].split) >= {"train", "val", "dev", "test", "cvdev"}
    ps = pd.read_csv(d / "paired_summary.csv")
    assert {"dev", "test", "cvdev"} <= set(ps.split)
    assert {"U-roll"} <= set(ps.comparator)
    st = pd.read_csv(d / "steps.csv")
    assert (st[st.config_id == "U-ft-x4"].steps == 4 * st[st.config_id == "U-ft"].steps.values).all()
    assert (d / "summary.md").exists() and (d / "steps_summary.csv").exists()

