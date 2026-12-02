"""python -m phantomjam.stage2.sweep --config Configs/stage2/candidates.toml --workers N [--only ID] [--dry-run]

Same protocol as stage1.sweep (spawned workers, 1 BLAS thread each, resumable via manifest.json, per-run logs) with
the Stage-2 trainer. Output root default: Results/stage2.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"          # must precede the numpy import (workers inherit this too)

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage1.sweep import load_config as _load1, task_list  # noqa: E402

WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage2"
MODELS = ("mlp", "lag", "history")
_ARR = {}


def load_config(path) -> dict:
    """Stage-1 loader plus Stage-2 defaults / validation (model, weights, history_len, tau0, ...)."""
    from phantomjam.stage2.train import DEFAULTS
    cfg = _load1(path)
    runs = []
    for r in cfg["runs"]:
        e = {**DEFAULTS, **r}
        if e["model"] not in MODELS:
            raise ValueError(f"{e['id']}: unknown model {e['model']}")
        if e["model"] == "history" and e["weights"] != "unconstrained":
            raise ValueError(f"{e['id']}: history model is unconstrained")
        if int(e["warmup"]) >= int(e["horizon"]):
            raise ValueError(f"{e['id']}: warmup must be < horizon")
        runs.append(e)
    return {"defaults": cfg["defaults"], "runs": runs}


def _work(args):
    entry, controller, seed, out_root, pairs_sha = args
    from phantomjam.stage1 import data as D
    from phantomjam.stage2 import train as T
    out_root = Path(out_root)
    name = f"{entry['id']}_{controller}_seed{seed}"
    logdir = out_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if "arr" not in _ARR:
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
    ap.add_argument("--config", default="Configs/stage2/candidates.toml")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append", help="run id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage2 import train as T
    cfg = load_config(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], t[1], t[2]))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        extra = {"lag": f"tau0={r['tau0']}", "history": f"L={r['history_len']}"}.get(r["model"], "")
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<11} {c:<8} seed {s}  ({r['model']} {r['weights']} {extra}, "
              f"rollout_weight={r['rollout_weight']}, horizon={r['horizon']}/{r['warmup']}, "
              f"max_epochs={r['max_epochs']}, patience={r['patience']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()

    def cost(r):                                       # longest fits first, for load balance
        base = {"mlp": 1.0, "lag": 1.2, "history": 1.3 if r["history_len"] <= 10 else 1.8}[r["model"]]
        return r["max_epochs"] * base * (r["horizon"] / 80.0 if r["rollout_weight"] else 0.2)
    todo.sort(key=lambda t: -cost(t[0]))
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
