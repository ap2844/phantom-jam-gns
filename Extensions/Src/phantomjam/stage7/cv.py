"""python -m phantomjam.stage7.cv --config Configs/stage7/controls.toml [--workers N] [--only ID] [--dry-run] [--out DIR]

CV version of U-ft / U-ft-x4: stage4 folds (imported unchanged), only the held-out controller's net is refitted, parent = the
fold-trained Stage-4 U-roll net (Results/stage4/cv/runs/U-roll/<fold>__<sub>_seed<k>, read-only), all fold rows of the type.
Output Results/stage7/cv/runs/<id>/<fold>__<sub>__<type>_seed<k>/ (resumable).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from phantomjam.stage4 import folds as F  # noqa: E402
from phantomjam.stage6 import cv as CV6  # noqa: E402
from phantomjam.stage6 import train as T  # noqa: E402
from phantomjam.stage6.common import replay_vehicle  # noqa: E402
from phantomjam.stage7.common import OUT, S4_CV, fit_u, load_config, load_type_system, run_name  # noqa: E402

KEY = ["event_id", "pair_id"]
_CACHE = {}


def cv_root(out) -> Path:
    return Path(out) / "cv"


def cv_tasks(cfg: dict, folds: list, only=None) -> list:
    tasks = []
    for cid in cfg["cv"].get("configs", []):
        if only and cid not in only:
            continue
        r = next(x for x in cfg["runs"] if x["id"] == cid)
        for s in r["seeds"]:
            for f in folds:
                for sub in f["subs"]:
                    tasks.append((r, f, sub, int(s)))
    return tasks


def task_dir(out, r, f, sub, s) -> Path:
    return T.run_dir(cv_root(out), r["id"], CV6.sub_prefix(f, sub) + run_name(f["controller"], s))


def _inputs():
    if "frame" not in _CACHE:
        pairs, events, frame = F.load_inputs()
        _CACHE.update(pairs=pairs, events=events, frame=frame)
    return _CACHE


def _work(args):
    entry, fold, sub, seed, out_root, pairs_sha, s4_cv = args
    out_root = Path(out_root)
    c = fold["controller"]
    name = f"{entry['id']}_{CV6.sub_prefix(fold, sub)}{run_name(c, seed)}"
    logdir = cv_root(out_root) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        dd = _inputs()
        data = F.prepare_fold_data(dd["frame"], c, sub["drop_run"], sub["drop_spans"], sub["val_run"])
        arr = F.to_arrays(data)
        held = F.held_rows(dd["events"], fold, sub)
        held_runs = set(held.run_id.astype(str))
        assert not (set(data.train.index) | set(data.validation.index)) & set(data.test.index)
        if sub["drop_run"] is not None:
            assert not (set(data.train.run_id.astype(str)) | set(data.validation.run_id.astype(str))) & held_runs
        pdir = CV6.parent_cv_dir(entry, fold, sub, seed, s4_cv)
        d = task_dir(out_root, entry, fold, sub, seed)
        d.mkdir(parents=True, exist_ok=True)
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} train_rows={len(arr.Xtr)} val_rows={len(arr.Xv)}")
            res, used, extra = fit_u(entry, c, seed, arr, pdir, log=log)
            man = T.save_run(d, entry, c, None, seed, used, res, time.time() - t0, pairs_sha,
                             extra={**extra, "cv_fold": fold["fold_id"], "cv_kind": fold["kind"], "cv_sub": sub["sub_id"],
                                    "held_out_event_ids": sorted(set(held.event_id.astype(str))),
                                    "validation_source": data.validation_source})
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def cv_predictions(entry: dict, seed: int, out, folds: list, pairs, events, notes: list | None = None):
    """CV-dev prediction frame (all dev event rows) for one (config, seed) or None if any fit is missing."""
    parts = []
    for f in folds:
        for sub in f["subs"]:
            sysm = load_type_system(entry, cv_root(out), [f["controller"]], seed, prefix=CV6.sub_prefix(f, sub))
            if sysm is None:
                if notes is not None:
                    notes.append(f"CV {entry['id']} seed {seed}: missing fit {CV6.sub_prefix(f, sub)}{f['controller']}")
                return None
            h = F.held_rows(events, f, sub).reset_index(drop=True)
            assert set(h.controller_type.astype(str)) == {f["controller"]}
            parts.append(replay_vehicle(sysm, pairs, h))
    pred = pd.concat(parts, ignore_index=True)
    dev = events[events.split.isin(F.DEV_SPLITS)]
    if pred.duplicated(KEY).any() or len(pred.merge(dev[KEY], on=KEY)) != len(dev) or len(pred) != len(dev):
        raise RuntimeError("CV-dev predictions do not cover every dev event row exactly once")
    return pred


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage7/controls.toml")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", action="append")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage4-cv-dir", default=str(S4_CV))
    a = ap.parse_args(argv)
    out = Path(a.out)
    pairs, events, frame = F.load_inputs()
    folds = F.build_folds(events, frame)
    cfg = load_config(a.config)
    tasks = cv_tasks(cfg, folds, a.only)
    todo = [t for t in tasks if not T.is_complete(task_dir(out, *t))]
    print(f"{len(tasks)} CV fits, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, f, s, seed in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<8} {CV6.sub_prefix(f, s) + run_name(f['controller'], seed):<60} ({f['kind']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    from phantomjam.stage4.sweep import run_pool
    sha = pairs_sha256()
    return run_pool(_work, [(r, f, s, seed, str(out), sha, a.stage4_cv_dir) for r, f, s, seed in todo], a.workers)


if __name__ == "__main__":
    sys.exit(main())
