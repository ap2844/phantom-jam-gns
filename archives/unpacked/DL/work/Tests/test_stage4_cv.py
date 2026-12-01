"""Stage 4 end-to-end smoke (tiny budgets, in-process, tmp dirs): full-data fit + every CV fold fit + CV-dev scoring +
evaluate. No pool, nothing written outside tmp_path."""
import numpy as np
import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage4 import cv as CV
from phantomjam.stage4 import evaluate as EV
from phantomjam.stage4 import folds as F
from phantomjam.stage4 import sweep as SW
from phantomjam.stage4 import train as T

TINY = """
[defaults]
max_epochs = 1
patience = 1
steps_per_epoch = 2
rollout_segments = 16
batch_size = 256
controllers = ["human", "ACC-min", "ACC-max"]
seeds = [0]
[[run]]
id = "U-roll"
lambda_D = 0.0
full_fit = false
[[run]]
id = "U-roll-D1"
lambda_D = 1.0
event_every = 1
[cv]
configs = ["U-roll", "U-roll-D1"]
"""


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("s4")
    cfgp = d / "tiny.toml"
    cfgp.write_text(TINY, encoding="utf-8")
    cfg = SW.load_config(cfgp)
    out = d / "out"
    pairs, events, frame = F.load_inputs()
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    for r, c, s in SW.task_list(cfg["runs"]):
        name, status, *_ = SW._work((r, c, s, str(out), sha))
        assert status == "ok", (name, status)
    folds = F.build_folds(events, frame)
    for r, f, sub, s in CV.cv_tasks(cfg, folds):
        name, status, *_ = CV._work((r, f, sub, s, str(out), sha))
        assert status == "ok", (name, status)
    return d, cfgp, out, cfg, folds, (pairs, events)


def test_manifests_and_fold_isolation(smoke):
    d, cfgp, out, cfg, folds, (pairs, events) = smoke
    man = T.run_dir(out, "U-roll-D1", "ACC-min", 0) / "manifest.json"
    import json
    m = json.loads(man.read_text())
    assert m["event_loss_active"] and m["n_train_event_pairs"] == 112 and m["n_val_event_pairs"] == 16
    f = next(x for x in folds if x["fold_id"].endswith("platoon5"))
    mm = json.loads((T.run_dir(CV.cv_root(out), "U-roll-D1", CV.sub_name(f, f["subs"][0]), 0) / "manifest.json").read_text())
    assert mm["n_train_event_pairs"] == 112 - 16 and mm["cv_kind"] == "run"
    assert not set(mm["held_out_event_ids"]) & set(events[(events.split == "train") & (events.run_id != f["run_id"])].event_id)


def test_cv_predictions_cover_dev_once(smoke):
    d, cfgp, out, cfg, folds, (pairs, events) = smoke
    p = CV.cv_predictions("U-roll-D1", 0, out, folds, pairs, events)
    dev = events[events.split.isin(["train", "val"])]
    assert len(p) == len(dev) and not p.duplicated(CV.KEY).any()
    assert np.isfinite(p.D_hat).sum() >= 150 - 5


def test_evaluate_runs(smoke):
    d, cfgp, out, cfg, folds, (pairs, events) = smoke
    assert EV.main(["--config", str(cfgp), "--out", str(out), "--n-boot", "20", "--n-boot-paired", "20"]) == 0
    s = pd.read_csv(out / "summary.csv")
    assert set(s.split) >= {"train", "val", "dev", "test", "cvdev"}
    cvd = s[(s.split == "cvdev") & (s.group == "overall") & (s.seed.astype(str) == "ensemble")]
    assert set(cvd.config_id) == {"U-roll", "U-roll-D1"}
    p = pd.read_csv(out / "paired_summary.csv")
    assert ((p.split == "cvdev") & (p.model_config == "U-roll-D1")).any()
