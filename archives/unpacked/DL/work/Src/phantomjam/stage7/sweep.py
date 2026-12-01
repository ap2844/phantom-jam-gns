"""python -m phantomjam.stage7.sweep --config Configs/stage7/controls.toml --workers N [--only ID] [--dry-run] [--out DIR]

Full-data U-ft / U-ft-x4 fits: one net per (controller type, seed), fine-tuned from the Stage-1 U-roll parent (read-only) on ALL
train rows of the type (no vehicle split). Resumable; output Results/stage7/runs/<id>/<type>_seed<k>/.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage7.common import OUT, S1_OUT, fit_u, load_config, run_name  # noqa: E402

_CACHE = {}


def task_list(runs, only=None) -> list:
    return [(r, c, int(s)) for r in runs if not only or r["id"] in only for c in r["controllers"] for s in r["seeds"]]


def parent_dir(entry: dict, controller: str, seed: int, s1_dir) -> Path:
    return Path(s1_dir) / "runs" / entry["parent"] / f"{controller}_seed{seed}"


def _work(args):
    entry, controller, seed, out_root, pairs_sha, s1_dir = args
    from phantomjam.stage1 import data as D
    from phantomjam.stage6 import train as T
    out_root = Path(out_root)
    name = f"{entry['id']}_{run_name(controller, seed)}"
    logdir = out_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if "arr" not in _CACHE:
            _CACHE["arr"] = D.load_arrays()
        d = T.run_dir(out_root, entry["id"], run_name(controller, seed))
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} pid={os.getpid()}")
            res, used, extra = fit_u(entry, controller, seed, _CACHE["arr"][controller],
                                     parent_dir(entry, controller, seed, s1_dir), log=log)
            man = T.save_run(d, entry, controller, None, seed, used, res, time.time() - t0, pairs_sha, extra)
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage7/controls.toml")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", action="append")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage1-dir", default=str(S1_OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage4.sweep import run_pool
    from phantomjam.stage6 import train as T
    cfg = load_config(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], run_name(t[1], t[2])))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<8} {c:<8} seed {s} (max_epochs={r['max_epochs']}, patience={r['patience']}, "
              f"lr={r['lr']}, steps/epoch={r['steps_per_epoch']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    return run_pool(_work, [(r, c, s, str(out), sha, a.stage1_dir) for r, c, s in todo], a.workers)


if __name__ == "__main__":
    sys.exit(main())
