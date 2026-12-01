"""python -m phantomjam.stage12.sweep --config Configs/stage12/e1.toml --item E1 [--cv] --workers N [--out Results/stage12] [--dry-run]

stage10.sweep with two hooks, everything else reused (config loader, waves, task lists, run_pool, train_g/fit_slot/save_run):
  * run key `a_source = "causal"`: training / validation targets `a` (full-data and CV-fold frames) come from stage12.causal; replay inputs,
    events, splits and folds stay the frozen ones;
  * `weights = "monotone"` is written to params.npz as `variant` (stage10._savez hard-codes "unconstrained").
V-ft parents with parent_src = "stage10" are looked up under <out>/runs (full) or <out>/cv/runs (CV; stage10 only supports stage-1 CV parents).
"""
from phantomjam.stage10 import sweep as S10  # noqa: E402  (sets BLAS threads = 1 before numpy is used)

import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from phantomjam.stage10 import train as T  # noqa: E402

WORK = S10.WORK
OUT = WORK / "Results" / "stage12"
ROOTS = {**S10.ROOTS, "stage10": OUT}
_C: dict = {}


def _savez12(path, p, arr, c):
    np.savez(path, **p, input_mean=arr.mean, input_std=arr.std, variant=np.array(str(c.get("weights", "unconstrained"))),
             act=np.array(c["act"]), out_c=np.array(np.nan if c["out_c"] is None else c["out_c"]),
             out_r=np.array(np.nan if c["out_r"] is None else c["out_r"]))


T._savez = _savez12


def _inputs(causal: bool):
    k = "causal" if causal else "frozen"
    if k not in _C:
        if causal:
            from phantomjam.stage12 import causal as C
            _C[k] = C.causal_inputs()
        else:
            from phantomjam.stage4 import folds as F
            _C[k] = F.load_inputs()
    return _C[k]


def _full_arrays(causal: bool):
    k = ("arr", causal)
    if k not in _C:
        from phantomjam.stage1 import data as D
        if causal:
            from phantomjam.stage12 import causal as C
            pairs = _inputs(False)[0]
            _C[k] = D.load_arrays(C.causal_pairs(pairs))
        else:
            _C[k] = D.load_arrays()
    return _C[k]


def _work(args):
    task, out_root, pairs_sha, roots = args
    e, c, k, seed, fold, sub = task
    causal = e.get("a_source", "frozen") == "causal"
    out_root = Path(out_root)
    name = f"{e['id']}_" + (S10.sub_prefix(fold, sub) if fold else "") + T.slot_name(c, k, seed)
    logdir = out_root / ("cv" if fold else "") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        d = S10.task_dir(out_root, task)
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as lf:
            def log(msg):
                lf.write(msg + "\n")
                lf.flush()
            extra = {"a_source": "causal" if causal else "frozen"}
            if fold is None:
                arr = _full_arrays(causal)[c]
                pdir = T.parent_dir(e, c, seed, roots) if e["model"] == "v-ft" else None
            else:
                from phantomjam.stage4 import folds as F
                _, events, frame = _inputs(causal)
                data = F.prepare_fold_data(frame, c, sub["drop_run"], sub["drop_spans"], sub["val_run"])
                arr = F.to_arrays(data)
                held = F.held_rows(events, fold, sub)
                assert not (set(data.train.index) | set(data.validation.index)) & set(data.test.index)
                if sub["drop_run"] is not None:
                    held_runs = set(held.run_id.astype(str))
                    assert not (set(data.train.run_id.astype(str)) | set(data.validation.run_id.astype(str))) & held_runs
                pre = f"{fold['fold_id']}__{sub['sub_id']}__"
                if e["model"] == "v-ft":
                    pdir = (Path(out_root) / "cv" / "runs" / e["parent"] / f"{pre}{T.slot_name(c, (None, None), seed)}"
                            if e.get("parent_src") == "stage10" else T.parent_dir(e, c, seed, roots, cv_prefix=pre[:-2]))
                else:
                    pdir = None
                extra.update({"cv_fold": fold["fold_id"], "cv_kind": fold["kind"], "cv_sub": sub["sub_id"],
                              "held_out_event_ids": sorted(set(held.event_id.astype(str))),
                              "validation_source": data.validation_source})
            log(f"start {name} pid={os.getpid()} causal={causal} train_rows={len(arr.Xtr)} val_rows={len(arr.Xv)}")
            res, used, ex = T.fit_slot(e, c, k, seed, arr, pdir=pdir, log=log)
            man = T.save_run(d, e, c, k, seed, used, res, time.time() - t0, pairs_sha, {**ex, **extra})
            log(f"done epochs={man['epochs_run']} best_epoch={man['best_epoch']} best_val={man['best_val_loss']:.6f}")
        return name, "ok", time.time() - t0, man["epochs_run"], man["best_epoch"], man["best_val_loss"]
    except Exception:
        tb = traceback.format_exc()
        (logdir / f"{name}.error.log").write_text(tb, encoding="utf-8")
        return name, "FAILED: " + tb.strip().splitlines()[-1], time.time() - t0, 0, 0, float("nan")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    from phantomjam.stage4.sweep import run_pool
    cfg = S10.load_config(a.config)
    item = S10.item_of(cfg, a.item)
    entries = [cfg["runs"][r] for r in item.get("runs", [])]
    out = Path(a.out)
    roots = {**ROOTS, "stage10": out}
    folds = None
    if a.cv:
        from phantomjam.stage4 import folds as F
        _, events, frame = F.load_inputs()
        folds = F.build_folds(events, frame)[:int(item.get("cv_max_folds") or 10 ** 6)]
    if any(e.get("a_source") == "causal" for e in entries) and not a.dry_run:
        from phantomjam.stage12 import causal as C            # build the cached causal column once, before workers start
        C.causal_a_cached(_inputs(False)[0])
    from phantomjam.stage1.data import pairs_sha256
    rc = 0
    ws = S10.waves(entries)
    for wi, w in enumerate(ws):
        tasks = S10.cv_tasks(w, folds) if a.cv else S10.full_tasks(w)
        todo = [t for t in tasks if not S10._is_done(out, t)]
        print(f"wave {wi}: {len(tasks)} fits, {len(tasks) - len(todo)} complete, {len(todo)} to run, workers={a.workers}", flush=True)
        if a.dry_run or not todo:
            continue
        todo.sort(key=lambda t: -S10.cost(t))
        sha = pairs_sha256()
        rc |= run_pool(_work, [(t, str(out), sha, roots) for t in todo], a.workers)
    return rc


if __name__ == "__main__":
    sys.exit(main())
