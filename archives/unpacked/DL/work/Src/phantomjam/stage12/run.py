"""python -m phantomjam.stage12.run --workers 14 [--smoke] [--out DIR] [--only E2 --only I5 --only E1]

Order E2 -> E3 (item id I5) -> E1. Each step is a subprocess with a done / failed marker (resumable); a failed step is retried ONCE with half the
workers (stage10.queue.run_step, with its `command` replaced). Then summarize -> STAGE12_SUMMARY.md and STAGE12_DONE.txt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from phantomjam.stage10 import queue as Q

WORK = Path(__file__).resolve().parents[3]
CFG = WORK / "Configs" / "stage12"
PLAN = [("E2", ["run"], None), ("I5", ["sweep", "evaluate"], "e3"), ("E1", ["sweep", "cv", "evaluate"], "e1")]
SMOKE_E2 = ["--n-rep", "3", "--n-runs", "6", "--T", "60", "--mlp-seeds", "2", "--mlp-steps", "200"]
_SMOKE = False


def cfg_path(name: str) -> str:
    return str(CFG / (name + ("_smoke" if _SMOKE else "") + ".toml"))


def command(step: str, item_id: str, cfg: str, out: str, workers: int) -> list:
    py = [sys.executable, "-u", "-m"]
    if item_id == "E2":
        return py + ["phantomjam.stage12.synth", "--out", str(Path(out) / "E2")] + (SMOKE_E2 if _SMOKE else [])
    if step == "evaluate":
        return py + ["phantomjam.stage10.evaluate", "--config", cfg, "--item", item_id, "--out", out]
    c = py + ["phantomjam.stage12.sweep", "--config", cfg, "--item", item_id, "--out", out, "--workers", str(workers)]
    return c + (["--cv"] if step == "cv" else [])


def main(argv=None):
    global _SMOKE
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", action="append")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    _SMOKE = a.smoke
    out = Path(a.out) if a.out else WORK / "Results" / "stage12" / ("_smoke" if a.smoke else "")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    qlog = out / "logs" / "stage12.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(qlog, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    Q.command = command
    status_path = out / "stage12_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    t0 = time.time()
    log(f"stage12 start workers={a.workers} smoke={a.smoke} out={out}")
    for item, steps, cname in PLAN:
        if a.only and item not in a.only:
            continue
        cfg = cfg_path(cname) if cname else ""
        for step in steps:
            try:
                status.setdefault(item, {})[step] = Q.run_step(item, step, cfg, out, a.workers, log)
            except Exception as exc:                                  # the driver must never die
                status.setdefault(item, {})[step] = {"status": "FAILED", "error": repr(exc)}
                log(f"{item}.{step}: driver error {exc!r}")
            Q._write(status_path, status)
    bad = [f"{i}.{s}" for i, d in status.items() for s, r in d.items() if r.get("status") == "FAILED"]
    log(f"steps finished after {(time.time() - t0) / 3600:.2f} h; failed: {bad or 'none'}")
    from phantomjam.stage12 import summarize as S
    rc = S.main(["--out", str(out), "--n-boot", str(a.n_boot)] + (["--smoke"] if a.smoke else []))
    (out / "STAGE12_DONE.txt").write_text(f"STAGE12_DONE {time.strftime('%Y-%m-%d %H:%M:%S')}\nfailed_steps={bad}\nsummarize_rc={rc}\n"
                                          f"summary: {out / 'STAGE12_SUMMARY.md'}\n", encoding="utf-8")
    log("STAGE12_DONE written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
