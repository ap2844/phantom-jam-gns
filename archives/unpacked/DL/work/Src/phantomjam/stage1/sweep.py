"""python -m phantomjam.stage1.sweep --config Configs/stage1/ablation.toml --workers N [--only ID] [--dry-run]

Spawned worker processes, one BLAS thread each (env set before numpy is imported), resumable (a run is
skipped when its manifest.json exists), per-run logs in Results/stage1/logs/.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"          # must precede the numpy import (workers inherit this too)

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage1"

_ARR = {}


def load_config(path) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    runs = []
    for r in cfg["run"]:
        runs.append({**cfg.get("defaults", {}), **r})
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run ids")
    return {"defaults": cfg.get("defaults", {}), "runs": runs}


def task_list(runs, only=None) -> list:
    tasks = []
    for r in runs:
        if only and r["id"] not in only:
            continue
        for c in r["controllers"]:
            for s in r["seeds"]:
                tasks.append((r, c, int(s)))
    return tasks


def _work(args):
    entry, controller, seed, out_root, pairs_sha = args
    from phantomjam.stage1 import data as D
    from phantomjam.stage1 import train as T
    out_root = Path(out_root)
    name = f"{entry['id']}_{controller}_seed{seed}"
    logdir = out_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if "arr" not in _ARR:                       # data loaded once per worker process
            _ARR["arr"] = D.load_arrays()
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} pid={os.getpid()} threads={os.environ.get('OPENBLAS_NUM_THREADS')}")
            man = T.run_and_save(entry, controller, seed, _ARR["arr"][controller], out_root, pairs_sha, log)
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage1/ablation.toml")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append", help="run id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage1 import train as T
    cfg = load_config(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], t[1], t[2]))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<11} {c:<8} seed {s}  ({r['weights']}, rollout_weight={r['rollout_weight']}, "
              f"max_epochs={r['max_epochs']}, patience={r['patience']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    # longest fits first (rollout runs, then 200-epoch runs) for load balance
    todo.sort(key=lambda t: -(t[0]["max_epochs"] * (1.0 if t[0]["rollout_weight"] else 0.2)))
    jobs = [(r, c, s, str(out), sha) for r, c, s in todo]
    ctx = mp.get_context("spawn")
    t0 = time.time()
    fails = 0
    with ctx.Pool(min(a.workers, len(jobs))) as pool:
        for i, (name, status, secs, ep, be, bv) in enumerate(pool.imap_unordered(_work, jobs), 1):
            fails += status != "ok"
            print(f"[{i}/{len(jobs)} {time.time() - t0:7.0f}s] {name}: {status} {secs:.0f}s epochs={ep} best_epoch={be} best_val={bv:.5f}",
                  flush=True)
    print(f"finished in {time.time() - t0:.0f}s, failures={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
