"""python -m phantomjam.stage5.sweep --config Configs/stage5/candidates.toml --workers N [--only ID] [--dry-run] [--out DIR]

Same protocol as stage2/3 sweeps (spawned workers, 1 BLAS thread each, resumable via manifest.json, per-run logs) with
models gru / lstm (stage5.rnn) and the cf / sign penalty MLPs (stage5.penalty). Output root default: Results/stage5.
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
from phantomjam.stage5 import registry  # noqa: E402
from phantomjam.stage5.worker import work  # noqa: E402

OUT = registry.OUT


def cost(r):
    base = {"mlp": 1.0, "lag": 1.2, "history": 1.8, "gru": 8.0, "lstm": 10.0}[r["model"]]
    if r["model"] == "mlp" and r["penalty_kind"] != "none" and float(r["penalty_weight"]) > 0:
        base = 1.5
    return r["max_epochs"] * base * (r["horizon"] / 80.0 if r["rollout_weight"] else 0.2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage5/candidates.toml")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append", help="run id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    registry.install()
    from phantomjam.stage2 import train as T
    cfg = registry.load_config5(a.config)
    out = Path(a.out)
    tasks = task_list(cfg["runs"], a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], t[1], t[2]))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, s in todo:
        extra = f"L={r['history_len']} H={r['hidden']}" if r["model"] in ("gru", "lstm") else ""
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<12} {c:<8} seed {s}  ({r['model']} {r['weights']} {extra}, "
              f"rollout_weight={r['rollout_weight']}, penalty={r['penalty_kind']} w={r['penalty_weight']}, "
              f"horizon={r['horizon']}/{r['warmup']}, max_epochs={r['max_epochs']}, patience={r['patience']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    todo.sort(key=lambda t: -cost(t[0]))                  # longest fits first, for load balance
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
