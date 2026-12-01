"""python -m phantomjam.stage4.cv --config Configs/stage4/candidates.toml [--workers N] [--only ID] [--dry-run]
                                  [--folds]  (print the fold table and exit)   [--score] (score existing CV fits)

Leave-one-run-out CV (folds.py) for the configs in the config's [cv] section. Fits go to
Results/stage4/cv/runs/<config>/<fold>__<sub>_seed<s>/ (resumable). CV-dev predictions = canonical Stage-0 replay of the
held-out run's (or held-out event's) dev events with the fold-trained net of that controller; all 152 dev event rows
(150 scored pairs) are covered exactly once per (config, seed). Other controllers' nets are never needed: a run
contains one controller only (checked in folds.build_folds), so reusing the full-data nets is vacuous.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phantomjam.stage0.nets import SubhiSystem  # noqa: E402
from phantomjam.stage0.replay_np import replay_events  # noqa: E402
from phantomjam.stage4 import folds as F  # noqa: E402
from phantomjam.stage4 import train as T  # noqa: E402
from phantomjam.stage4.sweep import OUT, load_config, run_pool  # noqa: E402

KEY = ["event_id", "pair_id"]
_CACHE = {}


def cv_root(out) -> Path:
    return Path(out) / "cv"


def sub_name(fold: dict, sub: dict) -> str:
    return f"{fold['fold_id']}__{sub['sub_id']}"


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


def _inputs():
    if "frame" not in _CACHE:
        pairs, events, frame = F.load_inputs()
        _CACHE.update(pairs=pairs, events=events, frame=frame)
    return _CACHE


def _work(args):
    entry, fold, sub, seed, out_root, pairs_sha = args
    from phantomjam.stage1 import data as D
    out_root = Path(out_root)
    name = f"{entry['id']}_{sub_name(fold, sub)}_seed{seed}"
    logdir = cv_root(out_root) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        dd = _inputs()
        c = fold["controller"]
        data = F.prepare_fold_data(dd["frame"], c, sub["drop_run"], sub["drop_spans"], sub["val_run"])
        arr = F.to_arrays(data)
        tr, va = F.sub_event_sets(dd["pairs"], dd["events"], c, sub)
        # guard: nothing from the held-out run / event, and no test rows, in the fit
        held = F.held_rows(dd["events"], fold, sub)
        assert not set(tr.meta.event_id) & set(held.event_id.astype(str)) and not set(va.meta.event_id) & set(held.event_id.astype(str))
        assert not (set(data.train.index) | set(data.validation.index)) & set(data.test.index)
        d = T.run_dir(cv_root(out_root), entry["id"], sub_name(fold, sub), seed)
        d.mkdir(parents=True, exist_ok=True)
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            log(f"start {name} train_rows={len(arr.Xtr)} val_rows={len(arr.Xv)} train_event_pairs={len(tr)} val_event_pairs={len(va)}")
            res = T.train_one(arr, entry, seed, log=log, events=tr, val_events=va)
            man = T.save_run(d, entry, c, seed, arr, res, time.time() - t0, pairs_sha,
                             extra={"cv_fold": fold["fold_id"], "cv_kind": fold["kind"], "cv_sub": sub["sub_id"],
                                    "held_out_event_ids": sorted(set(held.event_id.astype(str))),
                                    "validation_source": data.validation_source,
                                    "input_mean": data.input_mean.tolist(), "input_std": data.input_std.tolist()})
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def cv_predictions(config_id: str, seed: int, out, folds: list, pairs, events, notes: list | None = None):
    """CV-dev prediction frame (all dev event rows) for one (config, seed) or None if any fold fit is missing."""
    from phantomjam.stage1.evaluate import load_net
    parts = []
    for f in folds:
        for sub in f["subs"]:
            d = T.run_dir(cv_root(out), config_id, sub_name(f, sub), seed)
            if not T.is_complete(d):
                if notes is not None:
                    notes.append(f"CV {config_id} seed {seed}: missing fit {sub_name(f, sub)}")
                return None
            sysm = SubhiSystem({f["controller"]: load_net(d)})
            h = F.held_rows(events, f, sub).reset_index(drop=True)
            assert set(h.controller_type.astype(str)) == {f["controller"]}
            parts.append(replay_events(sysm, pairs, h))
    pred = pd.concat(parts, ignore_index=True)
    dev = events[events.split.isin(F.DEV_SPLITS)]
    if pred.duplicated(KEY).any() or len(pred.merge(dev[KEY], on=KEY)) != len(dev) or len(pred) != len(dev):
        raise RuntimeError("CV-dev predictions do not cover every dev event row exactly once")
    return pred


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage4/candidates.toml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", action="append", help="config id (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--folds", action="store_true", help="write/print the fold table and exit")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    pairs, events, frame = F.load_inputs()
    if a.folds:
        t = F.fold_table(pairs, events, frame)
        cv_root(out).mkdir(parents=True, exist_ok=True)
        t.to_csv(cv_root(out) / "fold_table.csv", index=False)
        print(t.drop(columns=["val_note"]).to_string())
        return 0
    cfg = load_config(a.config)
    folds = F.build_folds(events, frame)
    tasks = cv_tasks(cfg, folds, a.only)
    todo = [t for t in tasks if not T.is_complete(T.run_dir(cv_root(out), t[0]["id"], sub_name(t[1], t[2]), t[3]))]
    print(f"{len(tasks)} CV fits, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}")
    for r, f, s, seed in todo:
        print(f"  {'DRY ' if a.dry_run else ''}{r['id']:<11} {sub_name(f, s):<36} seed {seed} ({f['kind']}, {f['controller']})")
    if a.dry_run or not todo:
        return 0
    from phantomjam.stage1.data import pairs_sha256
    sha = pairs_sha256()
    return run_pool(_work, [(r, f, s, seed, str(out), sha) for r, f, s, seed in todo], a.workers)


if __name__ == "__main__":
    sys.exit(main())
