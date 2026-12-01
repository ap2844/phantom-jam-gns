"""End-to-end smoke of the stage-10 queue + summariser on tiny settings (real data, 1 seed, a few optimiser steps; ~2-3 min).
Output goes to Results/stage10/_smoke and is deleted afterwards. Needs the Stage-1/4/6 results on disk (read-only)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "Results" / "stage10" / "_smoke"
CFG = WORK / "Configs" / "stage10" / "smoke.toml"
NEED = [WORK / "Results" / "stage1" / "runs" / "U-roll" / "ACC-min_seed0", WORK / "Results" / "stage6" / "predictions" / "V-ft_ensemble.csv",
        WORK / "Results" / "stage4" / "cv" / "runs" / "U-roll"]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="stage 1/4/6 results not present")
def test_queue_and_summary_smoke():
    shutil.rmtree(OUT, ignore_errors=True)
    try:
        r = subprocess.run([sys.executable, "-m", "phantomjam.stage10.queue", "--config", str(CFG), "--out", str(OUT), "--workers", "3"],
                           cwd=str(WORK), capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        s = subprocess.run([sys.executable, "-m", "phantomjam.stage10.summarize", "--config", str(CFG), "--out", str(OUT), "--n-boot", "30"],
                           cwd=str(WORK), capture_output=True, text=True, timeout=900)
        assert s.returncode == 0, s.stdout[-2000:] + s.stderr[-3000:]
        text = (OUT / "OVERNIGHT_SUMMARY.md").read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 150
        for tag in ("## I1", "## I2", "## I3", "## I4", "## I5", "## I6", "## I7", "## I8", "## I9", "A4", "A5"):
            assert tag in text, tag
        status = (OUT / "queue_status.json").read_text(encoding="utf-8")
        assert "FAILED" not in status, status
    finally:
        pass          # keep the output for inspection until the next run; the directory is tiny and re-created each time
