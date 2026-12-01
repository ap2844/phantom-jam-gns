"""Sweep (spawn workers, resume, manifests) and evaluate on a tiny throw-away config in a tmp dir."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WORK = Path(__file__).resolve().parents[1]
PY = sys.executable

TINY = """
[defaults]
steps_per_epoch = 3
rollout_segments = 16
[[run]]
id = "T-mono"
weights = "monotone"
rollout_weight = 1.0
max_epochs = 2
patience = 5
controllers = ["human", "ACC-min", "ACC-max"]
seeds = [0, 1]
[[run]]
id = "T-unc-acc"
weights = "unconstrained"
rollout_weight = 0.0
max_epochs = 2
patience = 5
controllers = ["ACC-min"]
seeds = [0, 1]
fallback_config = "T-mono"
"""


def _run(args):
    import os
    env = {**os.environ, "PYTHONPATH": str(WORK / "Src")}
    return subprocess.run([PY, "-m", *args], cwd=WORK, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("s1")
    cfg = d / "tiny.toml"
    cfg.write_text(TINY)
    return d, cfg


def test_dry_run_real_config():
    r = _run(["phantomjam.stage1.sweep", "--config", "Configs/stage1/ablation.toml", "--dry-run",
              "--out", str(WORK / "Results" / "stage1_dryrun_nonexistent")])
    assert r.returncode == 0, r.stderr
    assert "50 fits in config" in r.stdout


def test_sweep_resume_and_manifest(tiny):
    d, cfg = tiny
    r = _run(["phantomjam.stage1.sweep", "--config", str(cfg), "--workers", "3", "--out", str(d)])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "failures=0" in r.stdout
    runs = sorted((d / "runs").glob("*/*"))
    assert len(runs) == 8
    m = json.loads((d / "runs" / "T-mono" / "ACC-max_seed1" / "manifest.json").read_text())
    for k in ("config", "seed", "code_sha256", "pairs_parquet_sha256", "wall_time_s", "epochs_run", "best_epoch",
              "best_val_loss", "numpy_version", "blas_threads"):
        assert k in m
    assert m["blas_threads"]["OPENBLAS_NUM_THREADS"] == "1" and m["epochs_run"] == 2 and m["n_params"] == 4481
    z = np.load(d / "runs" / "T-mono" / "ACC-max_seed1" / "params.npz")
    assert z["W1"].shape == (64, 3) and z["W1"].dtype == np.float32
    assert (d / "logs" / "T-mono_human_seed0.log").exists()
    # resume: nothing left to do
    r2 = _run(["phantomjam.stage1.sweep", "--config", str(cfg), "--workers", "3", "--out", str(d)])
    assert "0 to run" in r2.stdout
    # deleting a manifest makes just that run re-run
    (d / "runs" / "T-mono" / "human_seed0" / "manifest.json").unlink()
    r3 = _run(["phantomjam.stage1.sweep", "--config", str(cfg), "--dry-run", "--out", str(d)])
    assert "1 to run" in r3.stdout


def test_evaluate_tiny(tiny):
    d, cfg = tiny
    r = _run(["phantomjam.stage1.evaluate", "--config", str(cfg), "--out", str(d), "--n-boot", "20",
              "--n-boot-paired", "20"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert (d / "summary.csv").exists() and (d / "summary.md").exists()
    import pandas as pd
    s = pd.read_csv(d / "summary.csv")
    assert {"T-mono", "T-unc-acc"} <= set(s.config_id)
    assert (d / "predictions").exists()
