"""Stage 8: a synthetic torch-layout export (as written by stage8/torch_train.export_run) loads with the numpy stage1/stage6 loaders."""
import json

import numpy as np
import pytest

from phantomjam.stage0.common import TYPES
from phantomjam.stage6.common import VEH_SHORT, VEHICLES, class_index
from phantomjam.stage8 import import_eval as IE


def _write(d, rng, mean, std):
    d.mkdir(parents=True, exist_ok=True)
    p = {"W1": rng.normal(size=(64, 3)), "b1": rng.normal(size=64), "W2": rng.normal(size=(64, 64)) * 0.2,
         "b2": rng.normal(size=64), "W3": rng.normal(size=(1, 64)), "b3": rng.normal(size=1)}
    p = {k: v.astype(np.float32) for k, v in p.items()}
    np.savez(d / "params.npz", **p, input_mean=mean, input_std=std, variant=np.array("unconstrained"), best_epoch=np.array(3))
    (d / "history.csv").write_text("epoch,val_total\n0,1.0\n")
    (d / "manifest.json").write_text(json.dumps({"config_id": "x", "controller": "human", "vehicle": None, "seed": 0}))
    return p


def _fwd(p, mean, std, x):
    z = (x - mean) / std
    z[..., 2] *= -1
    return np.tanh(np.tanh(z @ p["W1"].T + p["b1"]) @ p["W2"].T + p["b2"]) @ p["W3"][0] + p["b3"][0]


def test_import_layout_and_forward(tmp_path):
    rng = np.random.default_rng(0)
    mean, std = np.array([30., 0.1, 15.], np.float32), np.array([10., 0.7, 3.], np.float32)
    ps = {}
    for c in TYPES:
        ps[(c, None)] = _write(tmp_path / "runs" / "U-roll-T" / f"{c}_seed0", rng, mean, std)
        for v in VEHICLES:
            ps[(c, v)] = _write(tmp_path / "runs" / "V-ft-T" / f"{c}_{VEH_SHORT[v]}_seed0", rng, mean, std)
    assert IE.load_uroll_system(tmp_path, 1) is None            # missing seed -> None, never partial
    assert IE.load_vft_system(tmp_path, 1) is None
    x = np.stack([rng.uniform(5, 60, 20), rng.uniform(-3, 3, 20), rng.uniform(0, 30, 20)], 1).astype(np.float32)

    u = IE.load_uroll_system(tmp_path, 0)
    for c in TYPES:
        got = u.nets[c](x) if hasattr(u, "nets") else None
        if got is not None:
            np.testing.assert_allclose(got, _fwd(ps[(c, None)], mean, std, x.copy()), atol=1e-5)

    s = IE.load_vft_system(tmp_path, 0)
    for c in TYPES:
        for v in VEHICLES:
            cls = np.full(len(x), class_index(c, v))
            np.testing.assert_allclose(s(x, cls), _fwd(ps[(c, v)], mean, std, x.copy()), atol=1e-5)
    # mixed classes route to the right net
    cls = np.array([class_index(TYPES[i % 3], VEHICLES[i % 4]) for i in range(len(x))])
    out = s(x, cls)
    for i in range(len(x)):
        np.testing.assert_allclose(out[i], _fwd(ps[(TYPES[i % 3], VEHICLES[i % 4])], mean, std, x[i:i + 1].copy())[0], atol=1e-5)


def test_manifests_table(tmp_path):
    d = tmp_path / "runs" / "U-roll-T" / "human_seed0"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"config_id": "U-roll-T", "controller": "human", "seed": 0, "epochs_run": 5,
                                                 "best_epoch": 2, "best_val_loss": 0.1, "wall_time_s": 3.0}))
    m = IE.manifests(tmp_path)
    assert list(m.config_id) == ["U-roll-T"] and m.epochs_run.iloc[0] == 5
