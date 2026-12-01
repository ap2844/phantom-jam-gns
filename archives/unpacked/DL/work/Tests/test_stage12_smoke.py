"""End-to-end smoke of the stage-12 runner on tiny settings (real data, 1 seed, a few optimiser steps; ~2 min). Output Results/stage12/_smoke."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "Results" / "stage12" / "_smoke"
NEED = [WORK / "Results" / "stage1" / "runs" / "U-roll" / "ACC-min_seed0", WORK / "Results" / "stage6" / "predictions" / "V-ft_ensemble.csv"]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="stage 1/6 results not present")
def test_runner_smoke():
    shutil.rmtree(OUT, ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "phantomjam.stage12.run", "--smoke", "--workers", "3", "--n-boot", "30"], cwd=str(WORK),
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    text = (OUT / "STAGE12_SUMMARY.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 120
    for tag in ("## E2", "## E3", "## E1", "P3 analytic identity: HOLDS"):
        assert tag in text, tag
    assert "FAILED: none" in text and (OUT / "STAGE12_DONE.txt").exists()
