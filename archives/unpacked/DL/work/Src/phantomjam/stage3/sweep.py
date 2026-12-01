"""python -m phantomjam.stage3.sweep --config Configs/stage3/candidates.toml --workers N [--only ID] [--dry-run]

Same protocol as stage2.sweep (spawned workers, 1 BLAS thread each, resumable via manifest.json, per-run logs) with
model="gru" and the gap-barrier keys available. Output root default: Results/stage3.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage1.sweep import task_list  # noqa: E402
from phantomjam.stage3 import registry  # noqa: E402
from phantomjam.stage3.worker import work  # noqa: E402

OUT = registry.OUT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage3/candidates.toml")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append", help="run id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    registry.install()
    from phantomjam.stage2 import train as T
    cfg = registry.load_config3(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], t[1], t[2]))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        extra = {"gru": f"L={r['history_len']} H={r['hidden']}", "history": f"L={r['history_len']}",
                 "lag": f"tau0={r['tau0']}"}.get(r["model"], "")
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<11} {c:<8} seed {s}  ({r['model']} {r['weights']} {extra}, "
              f"rollout_weight={r['rollout_weight']}, barrier w={r['gap_barrier_weight']} smin={r['gap_barrier_smin']}, "
              f"horizon={r['horizon']}/{r['warmup']}, max_epochs={r['max_epochs']}, patience={r['patience']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()

    def cost(r):                                       # longest fits first, for load balance
        base = {"mlp": 1.0, "lag": 1.2, "history": 1.3 if r["history_len"] <= 10 else 1.8,
                "gru": 4.0 * max(1.0, r["history_len"] / 30.0) * max(1.0, r["hidden"] / 36.0)}[r["model"]]
        return r["max_epochs"] * base * (r["horizon"] / 80.0 if r["rollout_weight"] else 0.2)
    todo.sort(key=lambda t: -cost(t[0]))
    jobs = [(r, c, s, str(out), sha) for r, c, s in todo]
    ctx = mp.get_context("spawn")
    t0 = time.time()
    fails = 0
    with ctx.Pool(min(a.workers, len(jobs))) as pool:
        for i, (name, status, secs, ep, be, bv) in enumerate(pool.imap_unordered(work, jobs), 1):
            fails += status != "ok"
            print(f"[{i}/{len(jobs)} {time.time() - t0:7.0f}s] {name}: {status} {secs:.0f}s epochs={ep} best_epoch={be} best_val={bv:.5f}",
                  flush=True)
    print(f"finished in {time.time() - t0:.0f}s, failures={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
