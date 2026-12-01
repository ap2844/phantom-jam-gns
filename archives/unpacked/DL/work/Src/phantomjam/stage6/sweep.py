"""python -m phantomjam.stage6.sweep --config Configs/stage6/candidates.toml --workers N [--only ID] [--dry-run] [--out DIR]

Full-data fits. Tasks: v-roll / v-ft = (controller, vehicle, seed) -> 4 nets per (type, seed);
v-emb = (controller, seed). Spawned workers (one BLAS thread each), resumable (manifest.json). Output default Results/stage6.
V-ft needs the Stage-1 parent nets (read-only): <stage1-dir>/runs/<parent>/<controller>_seed<k>/params.npz.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage6"
S1_OUT = WORK / "Results" / "stage1"
_CACHE = {}
MODELS = ("v-roll", "v-emb", "v-ft")


def load_config(path) -> dict:
    from phantomjam.stage6.train import DEFAULTS
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    runs = []
    for r in cfg["run"]:
        e = {**DEFAULTS, **cfg.get("defaults", {}), **r}
        if e["model"] not in MODELS:
            raise ValueError(f"{e['id']}: unknown model {e['model']}")
        if int(e["warmup"]) >= int(e["horizon"]):
            raise ValueError(f"{e['id']}: warmup must be < horizon")
        e.setdefault("controllers", ["human", "ACC-min", "ACC-max"])
        e.setdefault("seeds", [0, 1, 2, 3, 4])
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
    from phantomjam.stage6.common import VEHICLES
    tasks = []
    for r in runs:
        if only and r["id"] not in only:
            continue
        for c in r["controllers"]:
            for s in r["seeds"]:
                for v in ([None] if r["model"] == "v-emb" else VEHICLES):
                    tasks.append((r, c, v, int(s)))
    return tasks


def parent_dir(entry: dict, controller: str, seed: int, s1_dir: Path) -> Path:
    return Path(s1_dir) / "runs" / entry["parent"] / f"{controller}_seed{seed}"


def _work(args):
    entry, controller, vehicle, seed, out_root, pairs_sha, s1_dir = args
    from phantomjam.stage1 import data as D
    from phantomjam.stage6 import train as T
    out_root = Path(out_root)
    name = f"{entry['id']}_{T.slot_name(controller, vehicle, seed)}"
    logdir = out_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if "arr" not in _CACHE:
            _CACHE["arr"] = D.load_arrays()
        d = T.run_dir(out_root, entry["id"], T.slot_name(controller, vehicle, seed))
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} pid={os.getpid()}")
            pdir = parent_dir(entry, controller, seed, s1_dir) if entry["model"] == "v-ft" else None
            res, arr_used, extra = T.fit_slot(entry, controller, vehicle, seed, _CACHE["arr"][controller],
                                              parent_dir=pdir, log=log)
            man = T.save_run(d, entry, controller, vehicle, seed, arr_used, res, time.time() - t0, pairs_sha, extra)
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage6/candidates.toml")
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
    todo = [t for t in tasks if not T.is_complete(T.run_dir(out, t[0]["id"], T.slot_name(t[1], t[2], t[3])))]
    print(f"{len(tasks)} fits in config, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, c, v, s in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<8} {c:<8} {str(v):<17} seed {s} ({r['model']}, max_epochs={r['max_epochs']}, "
              f"patience={r['patience']}, lr={r['lr']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    todo.sort(key=lambda t: -(t[0]["max_epochs"] * (4.0 if t[0]["model"] == "v-emb" else 1.0)))
    return run_pool(_work, [(r, c, v, s, str(out), sha, a.stage1_dir) for r, c, v, s in todo], a.workers)


if __name__ == "__main__":
    sys.exit(main())
