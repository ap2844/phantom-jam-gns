"""python -m phantomjam.stage11.sweep [--config Configs/stage11/candidates.toml] [--cv] [--workers N] [--only ID] [--dry-run] [--out DIR]

Full-data (default) or leave-one-run-out CV (--cv; stage-4 folds, only the held-out run's controller is refitted) fits of
  cf-MLP-jac (CV only: fold parents), cf-V-ft (4 vehicle nets per type x seed), IDM-type, IDM-veh.
Waves: IDM + cf-MLP-jac fold parents first, then cf-V-ft (its parents: stage 5 full-data / stage-11 fold parents).
Resumable (manifest.json = complete). One BLAS thread per worker; never more than --workers processes.
Output: <out>/runs/<id>/<slot>/ (full), <out>/cv/runs/<id>/<fold>__<sub>__<slot>/ (CV).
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
OUT = WORK / "Results" / "stage11"
S5 = WORK / "Results" / "stage5"
DEFAULT_CONFIG = WORK / "Configs" / "stage11" / "candidates.toml"
CONTROLLERS = ["human", "ACC-min", "ACC-max"]
_CACHE = {}


def load_config(path=DEFAULT_CONFIG) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    runs = {}
    for r in cfg["run"]:
        e = {"controllers": list(CONTROLLERS), **cfg.get("defaults", {}), **r}
        if e["kind"] not in ("cfjac", "cf-vft", "idm"):
            raise ValueError(f"{e['id']}: unknown kind {e['kind']}")
        if e["id"] in runs:
            raise ValueError(f"duplicate run id {e['id']}")
        runs[e["id"]] = e
    return {"runs": runs}


def slot_keys(e: dict) -> list:
    from phantomjam.stage10 import train as T
    if e["kind"] == "cf-vft" or (e["kind"] == "idm" and e["slots"] == "veh"):
        return T.slot_keys("follower")
    return T.slot_keys("type")


def wave_of(e: dict) -> int:
    return 1 if e["kind"] == "cf-vft" else 0


def sub_prefix(fold: dict, sub: dict) -> str:
    return f"{fold['fold_id']}__{sub['sub_id']}__"


def tasks(entries: list, folds=None, wave=None) -> list:
    """(entry, controller, key, seed, fold, sub). Full-data when folds is None. cfjac has no full-data task (stage 5)."""
    out = []
    for e in entries:
        if wave is not None and wave_of(e) != wave:
            continue
        for s in e["seeds"]:
            if folds is None:
                if e["kind"] == "cfjac":
                    continue
                for c in e["controllers"]:
                    out += [(e, c, k, int(s), None, None) for k in slot_keys(e)]
            else:
                for f in folds:
                    if f["controller"] not in e["controllers"]:
                        continue
                    for sub in f["subs"]:
                        out += [(e, f["controller"], k, int(s), f, sub) for k in slot_keys(e)]
    return out


def task_dir(out, task) -> Path:
    from phantomjam.stage10 import train as T
    e, c, k, s, fold, sub = task
    if fold is None:
        return T.run_dir(Path(out), e["id"], T.slot_name(c, k, s))
    return T.run_dir(Path(out) / "cv", e["id"], sub_prefix(fold, sub) + T.slot_name(c, k, s))


def is_done(out, task) -> bool:
    from phantomjam.stage10 import train as T
    from phantomjam.stage11 import idm
    d = task_dir(out, task)
    return idm.is_complete(d) if task[0]["kind"] == "idm" else T.is_complete(d)


def parent_dir(entry, controller, seed, out, fold=None, sub=None) -> Path:
    from phantomjam.stage10 import train as T
    if fold is None:
        return S5 / "runs" / entry["parent"] / f"{controller}_seed{seed}"
    return T.run_dir(Path(out) / "cv", entry["parent"], sub_prefix(fold, sub) + T.slot_name(controller, (None, None), seed))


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


def fit_idm_slot(entry, arr, key) -> tuple:
    """IDM on the slot's TRAIN rows (canonical: training chunks only). Thin slot -> the type-level fit (fallback_type=true)."""
    from phantomjam.stage11 import idm
    f = arr.train_frame
    fb = {}
    if key[0] is not None:
        sub = f[f["follower_vehicle"].astype(str) == key[0]]
        try:
            idm.chunk_arrays(sub)
            f = sub
        except ValueError as exc:
            fb = {"fallback_type_level": True, "fallback_reason": str(exc)}
    return idm.fit_idm(f, seed=0), fb


def _work(args):
    from phantomjam.stage10 import train as T
    from phantomjam.stage11 import cf, idm
    task, out_root, pairs_sha = args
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
                extra = {"cv_fold": fold["fold_id"], "cv_kind": fold["kind"], "cv_sub": sub["sub_id"],
                         "held_out_event_ids": sorted(set(held.event_id.astype(str))),
                         "validation_source": data.validation_source}
            log(f"start {name} pid={os.getpid()} train_rows={len(arr.Xtr)} val_rows={len(arr.Xv)}")
            if e["kind"] == "idm":
                fit, fb = fit_idm_slot(e, arr, k)
                idm.save_fit(d, fit, {"config_id": e["id"], "controller": c, "key": list(k), **fb, **extra,
                                      "pairs_parquet_sha256": pairs_sha, "n_val_rows": int(len(arr.Xv))})
                return name, "ok", time.time() - t0, fit["generations"], 0, fit["train_speed_rmse"]
            if e["kind"] == "cfjac":
                res = cf.fit_cfjac_fold(e, seed, arr, log=log)
                used, ex = arr, {}
            else:
                pdir = parent_dir(e, c, seed, out_root, fold, sub)
                res, used, ex = cf.fit_cfvft_slot(e, c, k, seed, arr, pdir=pdir, log=log)
            man = T.save_run(d, e, c, k, seed, used, res, time.time() - t0, pairs_sha, {**ex, **extra})
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def cost(task) -> float:
    e = task[0]
    if e["kind"] == "idm":
        return 400.0 if task[2][0] is None else 100.0
    return float(e["max_epochs"]) * (1.0 if e["kind"] == "cfjac" else 0.5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", action="append")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-folds", type=int, default=0, help="smoke tests only")
    a = ap.parse_args(argv)
    from phantomjam.stage4.sweep import run_pool
    cfg = load_config(a.config)
    entries = [e for i, e in cfg["runs"].items() if not a.only or i in a.only]
    out = Path(a.out)
    folds = None
    if a.cv:
        from phantomjam.stage4 import folds as F
        _, events, frame = F.load_inputs()
        folds = F.build_folds(events, frame)
        if a.max_folds:
            folds = folds[:a.max_folds]
    from phantomjam.stage1.data import pairs_sha256
    rc = 0
    for w in (0, 1):
        ts = tasks(entries, folds, w)
        todo = [t for t in ts if not is_done(out, t)]
        print(f"wave {w}: {len(ts)} fits, {len(ts) - len(todo)} complete, {len(todo)} to run, workers={a.workers}", flush=True)
        if a.dry_run or not todo:
            continue
        todo.sort(key=lambda t: -cost(t))
        sha = pairs_sha256()
        rc |= run_pool(_work, [(t, str(out), sha) for t in todo], a.workers)
    return rc


if __name__ == "__main__":
    sys.exit(main())
