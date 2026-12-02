"""python -m phantomjam.stage10.sweep --config Configs/stage10/overnight.toml --item I1 [--cv] --workers N [--dry-run] [--out DIR]

Config-driven fits for one queue item (all `[[run]]` ids listed in the item). Full-data fits go to <out>/runs/<run>/<slot>/,
CV (stage-4 leave-one-run-out folds; only the held-out run's controller is refitted) to <out>/cv/runs/<run>/<fold>__<sub>__<slot>/.
Resumable (manifest.json = completeness). Runs whose parent is a stage-10 run (parent_src = "stage10") are scheduled in later
waves. One BLAS thread per worker; never more than --workers processes.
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
OUT = WORK / "Results" / "stage10"
ROOTS = {"stage1": WORK / "Results" / "stage1", "stage10": OUT, "stage4cv": WORK / "Results" / "stage4" / "cv",
         "stage6": WORK / "Results" / "stage6"}
DEFAULT_CONFIG = WORK / "Configs" / "stage10" / "overnight.toml"
_CACHE = {}
CONTROLLERS = ["human", "ACC-min", "ACC-max"]


def load_config(path) -> dict:
    from phantomjam.stage10.train import DEFAULTS, KEYMODES
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    runs = {}
    for r in cfg.get("run", []):
        e = {**DEFAULTS, "controllers": list(CONTROLLERS), "seeds": [0, 1, 2, 3, 4], "key": "follower",
             **cfg.get("defaults", {}), **r}
        if e["model"] not in ("v-ft", "u-type"):
            raise ValueError(f"{e['id']}: unknown model {e['model']}")
        if e["key"] not in KEYMODES:
            raise ValueError(f"{e['id']}: unknown key mode {e['key']}")
        if int(e["warmup"]) >= int(e["horizon"]):
            raise ValueError(f"{e['id']}: warmup must be < horizon")
        if e["id"] in runs:
            raise ValueError(f"duplicate run id {e['id']}")
        runs[e["id"]] = e
    items = cfg.get("item", [])
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    for it in items:
        for rid in it.get("runs", []):
            if rid not in runs:
                raise ValueError(f"item {it['id']}: run {rid} not defined")
    return {"runs": runs, "items": items, "raw": cfg}


def item_of(cfg: dict, item_id: str) -> dict:
    return next(i for i in cfg["items"] if i["id"] == item_id)


def waves(entries: list) -> list:
    """Dependency waves: a run with parent_src = stage10 follows the run that produces its parent."""
    ids = {e["id"] for e in entries}
    done, out, left = set(), [], list(entries)
    while left:
        w = [e for e in left if e.get("parent_src", "stage1") != "stage10" or e["parent"] in done or e["parent"] not in ids]
        if not w:
            raise ValueError("cyclic / unsatisfiable parent dependency")
        out.append(w)
        done |= {e["id"] for e in w}
        left = [e for e in left if e not in w]
    return out


def full_tasks(entries: list) -> list:
    from phantomjam.stage10 import train as T
    return [(e, c, k, int(s), None, None) for e in entries for c in e["controllers"]
            for k in T.slot_keys(e["key"]) for s in e["seeds"]]


def cv_tasks(entries: list, folds: list) -> list:
    from phantomjam.stage10 import train as T
    t = []
    for e in entries:
        for s in e["seeds"]:
            for f in folds:
                if f["controller"] not in e["controllers"]:
                    continue
                for sub in f["subs"]:
                    for k in T.slot_keys(e["key"]):
                        t.append((e, f["controller"], k, int(s), f, sub))
    return t


def sub_prefix(fold: dict, sub: dict) -> str:
    return f"{fold['fold_id']}__{sub['sub_id']}__"


def task_dir(out, task) -> Path:
    from phantomjam.stage10 import train as T
    e, c, k, s, fold, sub = task
    if fold is None:
        return T.run_dir(Path(out), e["id"], T.slot_name(c, k, s))
    return T.run_dir(Path(out) / "cv", e["id"], sub_prefix(fold, sub) + T.slot_name(c, k, s))


def _full_arrays():
    if "arr" not in _CACHE:
        from phantomjam.stage1 import data as D
        _CACHE["arr"] = D.load_arrays()
    return _CACHE["arr"]


def _cv_inputs():
    if "frame" not in _CACHE:
        from phantomjam.stage4 import folds as F
        pairs, events, frame = F.load_inputs()
        _CACHE.update(pairs=pairs, events=events, frame=frame)
    return _CACHE


def _work(args):
    from phantomjam.stage10 import train as T
    task, out_root, pairs_sha, roots = args
    e, c, k, seed, fold, sub = task
    out_root = Path(out_root)
    name = f"{e['id']}_" + (sub_prefix(fold, sub) if fold else "") + T.slot_name(c, k, seed)
    logdir = out_root / ("cv" if fold else "") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        d = task_dir(out_root, task)
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            extra = {}
            if fold is None:
                arr = _full_arrays()[c]
                pdir = T.parent_dir(e, c, seed, roots) if e["model"] == "v-ft" else None
            else:
                from phantomjam.stage4 import folds as F
                dd = _cv_inputs()
                data = F.prepare_fold_data(dd["frame"], c, sub["drop_run"], sub["drop_spans"], sub["val_run"])
                arr = F.to_arrays(data)
                held = F.held_rows(dd["events"], fold, sub)
                assert not (set(data.train.index) | set(data.validation.index)) & set(data.test.index)
                if sub["drop_run"] is not None:
                    held_runs = set(held.run_id.astype(str))
                    assert not (set(data.train.run_id.astype(str)) | set(data.validation.run_id.astype(str))) & held_runs
                pdir = (T.parent_dir(e, c, seed, roots, cv_prefix=f"{fold['fold_id']}__{sub['sub_id']}")
                        if e["model"] == "v-ft" else None)
                extra = {"cv_fold": fold["fold_id"], "cv_kind": fold["kind"], "cv_sub": sub["sub_id"],
                         "held_out_event_ids": sorted(set(held.event_id.astype(str))),
                         "validation_source": data.validation_source}
            log(f"start {name} pid={os.getpid()} train_rows={len(arr.Xtr)} val_rows={len(arr.Xv)}")
            res, used, ex = T.fit_slot(e, c, k, seed, arr, pdir=pdir, log=log)
            man = T.save_run(d, e, c, k, seed, used, res, time.time() - t0, pairs_sha, {**ex, **extra})
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def cost(task) -> float:
    e = task[0]
    return float(e["max_epochs"]) * (1.0 if e["model"] == "u-type" else 0.5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--item", required=True)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage4.sweep import run_pool
    cfg = load_config(a.config)
    item = item_of(cfg, a.item)
    entries = [cfg["runs"][r] for r in item.get("runs", [])]
    out = Path(a.out)
    roots = {**ROOTS, "stage10": out}
    folds = None
    if a.cv:
        from phantomjam.stage4 import folds as F
        _, events, frame = F.load_inputs()
        folds = F.build_folds(events, frame)[:int(item.get("cv_max_folds") or 10 ** 6)]     # cv_max_folds: smoke tests only
    from phantomjam.stage1.data import pairs_sha256
    rc = 0
    for wi, w in enumerate(waves(entries)):
        tasks = cv_tasks(w, folds) if a.cv else full_tasks(w)
        todo = [t for t in tasks if not _is_done(out, t)]
        print(f"wave {wi}: {len(tasks)} fits, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}", flush=True)
        if a.dry_run or not todo:
            continue
        todo.sort(key=lambda t: -cost(t))
        sha = pairs_sha256()
        rc |= run_pool(_work, [(t, str(out), sha, roots) for t in todo], a.workers)
        if rc and wi + 1 < len(waves(entries)):
            print("wave had failures; later waves will skip tasks whose parent is missing", flush=True)
    return rc


def _is_done(out, task) -> bool:
    from phantomjam.stage10 import train as T
    return T.is_complete(task_dir(out, task))


if __name__ == "__main__":
    sys.exit(main())

