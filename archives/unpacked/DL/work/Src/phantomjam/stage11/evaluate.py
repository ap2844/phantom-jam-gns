"""python -m phantomjam.stage11.evaluate [--out Results/stage11]

Canonical stage-0 replay (key-conditioned wrapper of stage 10) of every stage-11 fit, full-data and CV-dev, per seed + seed-mean
ensemble: <out>/predictions/<id>_{seed<k>,ensemble}.csv and <out>/cv/predictions/. Missing fits -> notes.json, never dropped.
cf-MLP-jac full-data predictions are the stage-5 ones (read-only); its CV predictions are written here.
Scoring / paired bootstraps / report: stage11.summarize.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.common import TYPES
from phantomjam.stage1.evaluate import _norm, ensemble
from phantomjam.stage10 import evalcore as E
from phantomjam.stage10 import train as T
from phantomjam.stage11 import idm as IDM
from phantomjam.stage11.sweep import DEFAULT_CONFIG, OUT, load_config, slot_keys, sub_prefix

KEY = E.KEY


def pred_path(out: Path, rid: str, seed, cv: bool = False) -> Path:
    return Path(out) / ("cv/predictions" if cv else "predictions") / (f"{rid}_" + ("ensemble" if seed == "ens" else f"seed{seed}") + ".csv")


def _idm_slots(entry, root, controller, seed, prefix=""):
    d = {k: T.run_dir(root, entry["id"], prefix + T.slot_name(controller, k, seed)) for k in slot_keys(entry)}
    if not all(IDM.is_complete(p) for p in d.values()):
        return None
    return {k: IDM.load_slot(p) for k, p in d.items()}


def load_parts(entry, root, controller, seed, prefix=""):
    return (_idm_slots(entry, root, controller, seed, prefix) if entry["kind"] == "idm"
            else E.load_slots({**entry, "key": "follower" if entry["kind"] == "cf-vft" else "type"}, root, controller, seed, prefix))


def keymode(entry) -> str:
    return "follower" if (entry["kind"] == "cf-vft" or entry.get("slots") == "veh") else "type"


def full_pred(entry, root, seed, pairs, events, notes):
    parts = {c: load_parts(entry, root, c, seed) for c in TYPES}
    miss = [c for c, o in parts.items() if o is None]
    if miss:
        notes.append(f"{entry['id']} seed {seed}: missing full-data fits for {miss}")
        return None
    return _norm(E.replay_keyed(E.build_system(keymode(entry), parts), pairs, events, keymode(entry)))


def cv_pred(entry, root, seed, folds, pairs, events, notes):
    from phantomjam.stage4 import folds as F
    parts = []
    for f in folds:
        for sub in f["subs"]:
            pre = sub_prefix(f, sub)
            obj = load_parts(entry, Path(root) / "cv", f["controller"], seed, pre)
            if obj is None:
                notes.append(f"CV {entry['id']} seed {seed}: missing fit {pre}{f['controller']}")
                return None
            h = F.held_rows(events, f, sub).reset_index(drop=True)
            parts.append(E.replay_keyed(E.build_system(keymode(entry), {f["controller"]: obj}), pairs, h, keymode(entry)))
    pred = pd.concat(parts, ignore_index=True)
    dev = events[events.split.isin(F.DEV_SPLITS)]
    if pred.duplicated(KEY).any() or len(pred.merge(dev[KEY], on=KEY)) != len(dev) or len(pred) != len(dev):
        raise RuntimeError("CV-dev predictions do not cover every dev event row exactly once")
    return _norm(pred)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", action="append")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    cfg = load_config(a.config)
    from phantomjam.stage4 import folds as F
    pairs, events, frame = F.load_inputs()
    folds = F.build_folds(events, frame)
    notes: list = []
    for rid, e in cfg["runs"].items():
        if a.only and rid not in a.only:
            continue
        for cv in (False, True):
            if e["kind"] == "cfjac" and not cv:
                continue                                          # stage-5 predictions are used as they are
            ps = {}
            for s in e["seeds"]:
                p = cv_pred(e, out, s, folds, pairs, events, notes) if cv else full_pred(e, out, s, pairs, events, notes)
                if p is not None:
                    E.write_pred(p, pred_path(out, rid, s, cv))
                    ps[s] = p
            if ps:
                E.write_pred(ensemble(list(ps.values())), pred_path(out, rid, "ens", cv))
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluate_notes.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    print(f"stage11 evaluate done in {time.time() - t0:.0f}s; notes={len(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
