"""python -m phantomjam.stage10.queue --workers 14 [--config ...] [--out Results/stage10] [--only I1 --only I5] [--dry-run]

Runs the OVERNIGHT_PLAN items in priority (file) order. Per item: sweep (full-data fits) -> cv (if the item has cv) -> evaluate.
Each step is a subprocess (`python -m phantomjam.stage10.sweep|evaluate`), logged to <out>/logs/<item>.<step>.log; completion
marker <out>/markers/<item>.<step>.done.json (resumable: done steps are skipped; fits inside a step are resumable too).
A failed step is retried ONCE with half the workers; if it still fails it is marked <item>.<step>.failed.json and the queue
continues (the evaluate step still runs on whatever fits exist). The sweep subprocess is the only multi-process part, so at most
--workers worker processes exist at any time (the driver and the sweep parent are idle).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from phantomjam.stage10.sweep import DEFAULT_CONFIG, ROOTS, WORK, load_config


def steps_of(item: dict) -> list:
    kind = item.get("kind", "fits")
    if kind != "fits":
        return ["evaluate"]
    s = []
    if item.get("runs"):
        s.append("sweep")
        if item.get("cv"):
            s.append("cv")
    return s + ["evaluate"]


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def command(step: str, item_id: str, cfg_path: str, out: str, workers: int) -> list:
    py = [sys.executable, "-u", "-m"]
    if step == "evaluate":
        return py + ["phantomjam.stage10.evaluate", "--config", cfg_path, "--item", item_id, "--out", out]
    cmd = py + ["phantomjam.stage10.sweep", "--config", cfg_path, "--item", item_id, "--out", out, "--workers", str(workers)]
    return cmd + (["--cv"] if step == "cv" else [])


def run_step(item_id, step, cfg_path, out: Path, workers: int, log) -> dict:
    mk = out / "markers"
    done, failed = mk / f"{item_id}.{step}.done.json", mk / f"{item_id}.{step}.failed.json"
    if done.exists():
        log(f"{item_id}.{step}: already done, skipping")
        return {"status": "skipped-done"}
    failed.unlink(missing_ok=True)
    attempts = []
    for attempt, w in enumerate((workers, max(1, workers // 2))):
        lf = out / "logs" / f"{item_id}.{step}.log"
        lf.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        log(f"{item_id}.{step}: attempt {attempt + 1} workers={w}")
        with open(lf, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== attempt {attempt + 1} workers={w} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            fh.flush()
            try:
                rc = subprocess.call(command(step, item_id, cfg_path, str(out), w), cwd=str(WORK), stdout=fh,
                                     stderr=subprocess.STDOUT)
            except Exception as exc:  # launch failure
                fh.write(f"launch error: {exc!r}\n")
                rc = 99
        attempts.append({"attempt": attempt + 1, "workers": w, "rc": rc, "seconds": round(time.time() - t0, 1)})
        log(f"{item_id}.{step}: rc={rc} in {time.time() - t0:.0f}s")
        if rc == 0:
            _write(done, {"attempts": attempts, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            return {"status": "ok", "attempts": attempts}
    _write(failed, {"attempts": attempts, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    return {"status": "FAILED", "attempts": attempts}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(ROOTS["stage10"]))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cfg = load_config(a.config)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    qlog = out / "logs" / "queue.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(qlog, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    items = [i for i in cfg["items"] if not a.only or i["id"] in a.only]
    if a.dry_run:
        for it in items:
            print(it["id"], it.get("hyp"), steps_of(it), it.get("title"))
        return 0
    status_path = out / "queue_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    t0 = time.time()
    log(f"queue start: {len(items)} items, workers={a.workers}, config={a.config}")
    for it in items:
        st = status.setdefault(it["id"], {})
        for step in steps_of(it):
            try:
                st[step] = run_step(it["id"], step, a.config, out, a.workers, log)
            except Exception as exc:                         # the driver itself must never die
                st[step] = {"status": "FAILED", "error": repr(exc)}
                log(f"{it['id']}.{step}: driver error {exc!r}")
            _write(status_path, status)
    bad = [(i, s) for i, d in status.items() for s, r in d.items() if r.get("status") == "FAILED"]
    log(f"queue end after {(time.time() - t0) / 3600:.2f} h; failed steps: {bad or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
