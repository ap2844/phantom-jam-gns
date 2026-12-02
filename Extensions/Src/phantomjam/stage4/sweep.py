"""python -m phantomjam.stage4.sweep --config Configs/stage4/candidates.toml --workers N [--only ID] [--dry-run]

Full-data fits (stage1 protocol + event loss). Spawned workers, one BLAS thread each, resumable (manifest.json),
logs in Results/stage4/logs/. Runs with `full_fit = false` (e.g. U-roll, present only for the CV section; its
full-data nets are Stage 1's) are skipped here. Output root default: Results/stage4.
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
OUT = WORK / "Results" / "stage4"
_CACHE = {}


def load_config(path) -> dict:
    from phantomjam.stage4.train import DEFAULTS
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    runs = []
    for r in cfg["run"]:
        e = {**DEFAULTS, **cfg.get("defaults", {}), **r}
        e.setdefault("full_fit", True)
        if int(e["warmup"]) >= int(e["horizon"]):
            raise ValueError(f"{e['id']}: warmup must be < horizon")
        runs.append(e)
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run ids")
    cv = cfg.get("cv", {})
    for cid in cv.get("configs", []):
        if cid not in ids:
            raise ValueError(f"cv config {cid} not defined in [[run]]")
    return {"defaults": cfg.get("defaults", {}), "runs": runs, "cv": cv}


def task_list(runs, only=None) -> list:
    return [(r, c, int(s)) for r in runs if r["full_fit"] and (not only or r["id"] in only)
            for c in r["controllers"] for s in r["seeds"]]


def _inputs():
    if "arr" not in _CACHE:
        from phantomjam.stage1 import data as D
        from phantomjam.stage4 import folds as F
        pairs, events, _ = F.load_inputs()
        _CACHE.update(arr=D.load_arrays(pairs), pairs=pairs, events=events)
    return _CACHE


def _work(args):
    entry, controller, seed, out_root, pairs_sha = args
    from phantomjam.stage4 import folds as F
    from phantomjam.stage4 import train as T
    out_root = Path(out_root)
    name = f"{entry['id']}_{controller}_seed{seed}"
    logdir = out_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        dd = _inputs()
        ev = dd["events"]
        ev = ev[ev.controller_type.astype(str) == controller]
        tr = F.EL.build_event_batch(dd["pairs"], ev[ev.split == "train"], controller)
        va = F.EL.build_event_batch(dd["pairs"], ev[ev.split == "val"], controller)
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} pid={os.getpid()} train_event_pairs={len(tr)} val_event_pairs={len(va)} "
                f"excluded={tr.excluded}")
            man = T.run_and_save(entry, controller, seed, dd["arr"][controller], out_root, pairs_sha, tr, va, log)
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def run_pool(fn, jobs, workers):
    ctx = mp.get_context("spawn")
    t0 = time.time()
    fails = 0
    with ctx.Pool(min(workers, len(jobs))) as pool:
        for i, (name, status, secs, ep, be, bv) in enumerate(pool.imap_unordered(fn, jobs), 1):
            fails += status != "ok"
            print(f"[{i}/{len(jobs)} {time.time() - t0:7.0f}s] {name}: {status} {secs:.0f}s epochs={ep} "
                  f"best_epoch={be} best_val={bv:.5f}", flush=True)
    print(f"finished in {time.time() - t0:.0f}s, failures={fails}")
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage4/candidates.toml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", action="append", help="run id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage4 import train as T
    cfg = load_config(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], t[1], t[2]))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<11} {c:<8} seed {s}  ({r['weights']}, lambda_D={r['lambda_D']}, "
              f"rollout_weight={r['rollout_weight']}, max_epochs={r['max_epochs']}, selection={r['selection']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    todo.sort(key=lambda t: -(t[0]["max_epochs"] * (1.0 if t[0]["rollout_weight"] else 0.2)))
    return run_pool(_work, [(r, c, s, str(out), sha) for r, c, s in todo], a.workers)


if __name__ == "__main__":
    sys.exit(main())

