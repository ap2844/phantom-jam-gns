"""Stage 6 end-to-end smoke (tiny budgets, in-process, tmp dirs): full-data fits of V-roll / V-emb / V-ft, every CV fold fit,
CV-dev scoring and evaluate (with paired bootstraps vs the stored Stage-1 / Stage-4 U-roll predictions). Nothing is written outside tmp_path."""
from pathlib import Path

import pandas as pd
import pytest

import phantomjam.stage0  # noqa: F401
from phantomjam.stage4 import folds as F
from phantomjam.stage6 import cv as CV
from phantomjam.stage6 import evaluate as EV
from phantomjam.stage6 import sweep as SW
from phantomjam.stage6 import train as T

WORK = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (WORK / "Results" / "stage4" / "cv" / "runs" / "U-roll").exists()
                                or not (WORK / "Results" / "stage1" / "runs" / "U-roll").exists(),
                                reason="Stage-1/4 U-roll results not present")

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
id = "V-roll"
model = "v-roll"
[[run]]
id = "V-emb"
model = "v-emb"
[[run]]
id = "V-ft"
model = "v-ft"
lr = 3.0e-4
[cv]
configs = ["V-emb", "V-roll", "V-ft"]
"""


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("s6")
    cfgp = d / "tiny.toml"
    cfgp.write_text(TINY, encoding="utf-8")
    cfg = SW.load_config(cfgp)
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    tasks = SW.task_list(cfg["runs"])
    assert len(tasks) == 3 * (4 + 1 + 4)
    for r, c, v, s in tasks:
        name, status, *_ = SW._work((r, c, v, s, str(d), sha, str(SW.S1_OUT)))
        assert status == "ok", (name, status)
    pairs, events, frame = F.load_inputs()
    folds = F.build_folds(events, frame)
    ctasks = CV.cv_tasks(cfg, folds)
    for r, f, sub, v, s in ctasks:
        name, status, *_ = CV._work((r, f, sub, v, s, str(d), sha, str(CV.S4_CV)))
        assert status == "ok", (name, status)
    EV.main(["--config", str(cfgp), "--out", str(d), "--n-boot", "20", "--n-boot-paired", "20"])
    return d, cfg, ctasks


def test_fits_complete_and_manifests(smoke):
    d, cfg, ctasks = smoke
    for r, c, v, s in SW.task_list(cfg["runs"]):
        assert T.is_complete(T.run_dir(d, r["id"], T.slot_name(c, v, s)))
    assert all(CV.task_dir(d, *t).exists() for t in ctasks)


def test_evaluate_outputs(smoke):
    d, _, _ = smoke
    s = pd.read_csv(d / "summary.csv")
    for cid in ("V-roll", "V-emb", "V-ft"):
        assert set(s[s.config_id == cid].split) >= {"train", "val", "dev", "test", "cvdev"}
        cvd = s[(s.config_id == cid) & (s.split == "cvdev") & (s.group == "overall") & (s.seed.astype(str) == "ensemble")]
        assert len(cvd) == 1
    vd = pd.read_csv(d / "vehicle_diagnostics.csv")
    assert {"stage1:U-roll", "stage4cv:U-roll", "V-roll"} <= set(vd.config_id)
    assert {"mean_D", "mean_Dhat", "spearman_within"} <= set(vd.columns)
    assert len(vd[(vd.config_id == "V-roll") & (vd.split == "test") & (vd.seed.astype(str) == "ensemble")]) == 12
    ps = pd.read_csv(d / "paired_summary.csv")
    assert {"dev", "test", "cvdev"} <= set(ps.split)
    assert (d / "summary.md").exists() and (d / "vehicle_summary.csv").exists()
    notes_free = "SKIPPED" not in (d / "summary.md").read_text(encoding="utf-8")
    assert notes_free
