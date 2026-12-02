"""python -m phantomjam.stage10.evaluate --item I1 [--config ...] [--out Results/stage10]

Evaluation step of one queue item: replay predictions (full-data and CV-dev) of every run in the item, per seed + seed-mean
ensemble, written as CSV under <out>/<item>/predictions (+ cv/predictions); analysis items write their own tables. Missing fits
are reported in <out>/<item>/notes.json, never dropped silently. Scoring / paired bootstraps are done by summarize.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage10 import analyses as A
from phantomjam.stage10 import evalcore as E
from phantomjam.stage10.sweep import DEFAULT_CONFIG, ROOTS, item_of, load_config


def sfx(ckpt: str) -> str:
    return "" if ckpt == "sel" else f"@{ckpt}"


def pred_path(out: Path, item_id: str, run_id: str, ckpt: str, seed, cv: bool = False) -> Path:
    name = f"{run_id}{sfx(ckpt)}_" + ("ensemble" if seed == "ens" else f"seed{seed}") + ".csv"
    return out / item_id / ("cv" if cv else "") / "predictions" / name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--item", required=True)
    ap.add_argument("--out", default=str(ROOTS["stage10"]))
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    roots = {**ROOTS, "stage10": out}
    cfg = load_config(a.config)
    item = item_of(cfg, a.item)
    kind = item.get("kind", "fits")
    from phantomjam.stage1 import data as D
    from phantomjam.stage4 import folds as F
    pairs, events, frame = F.load_inputs()
    notes: list = []
    idir = out / item["id"]
    idir.mkdir(parents=True, exist_ok=True)
    if kind == "fits":
        arr = D.load_arrays(pairs) if (item.get("margins") or item.get("position_check")) else None
        folds = F.build_folds(events, frame)[:int(item.get("cv_max_folds") or 10 ** 6)] if item.get("cv") else None
        d2_preds: dict = {}
        for rid in item["runs"]:
            entry = cfg["runs"][rid]
            for ckpt in entry.get("ckpts", ["sel"]):
                seeds_ok = []
                for s in entry["seeds"]:
                    p = E.full_predictions(entry, out, s, pairs, events, ckpt, notes)
                    if p is None:
                        continue
                    E.write_pred(p, pred_path(out, item["id"], rid, ckpt, s))
                    d2_preds.setdefault((rid, ckpt), {})[s] = p
                    seeds_ok.append(s)
                if seeds_ok:
                    E.write_pred(E.ensemble([d2_preds[(rid, ckpt)][s] for s in seeds_ok]), pred_path(out, item["id"], rid, ckpt, "ens"))
                if folds is not None:
                    cvs = []
                    for s in entry["seeds"]:
                        p = E.cv_predictions(entry, out, s, folds, pairs, events, ckpt, notes, partial=bool(item.get("cv_max_folds")))
                        if p is not None:
                            E.write_pred(p, pred_path(out, item["id"], rid, ckpt, s, cv=True))
                            cvs.append(p)
                    if cvs:
                        E.write_pred(E.ensemble(cvs), pred_path(out, item["id"], rid, ckpt, "ens", cv=True))
        if item.get("margins"):
            models = [{"label": r, "src": "stage10", "run": r, "per": "type", "ckpt": c}
                      for r in item["runs"] for c in cfg["runs"][r].get("ckpts", ["sel"])]
            seeds = sorted({s for r in item["runs"] for s in cfg["runs"][r]["seeds"]})
            A.margin_table(models, roots, arr, seeds, notes).to_csv(idir / "margins.csv", index=False)
            rows = []
            for m in models:
                rows += A.event_margin_rows(m, roots, arr, seeds, pairs, events, d2_preds.get((m["run"], m["ckpt"]), {}))
            pd.DataFrame(rows).to_csv(idir / "d2_disagreement.csv", index=False)
        if item.get("position_check"):
            (idir / "position_check.json").write_text(json.dumps(A.position_check(pairs, events), indent=1), encoding="utf-8")
    elif kind == "ar1":
        A.run_ar1(item, out, roots, pairs, events, D.load_arrays(pairs), notes)
    elif kind == "ceiling":
        A.run_ceiling(item, out, pairs, events, notes)
    elif kind == "margin":
        seeds = item.get("seeds", [0, 1, 2, 3, 4])
        A.margin_table(item["models"], roots, D.load_arrays(pairs), seeds, notes).to_csv(idir / "margins.csv", index=False)
    else:
        raise ValueError(f"unknown item kind {kind}")
    (idir / "notes.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    print(f"evaluate {item['id']} ({kind}) done in {time.time() - t0:.0f}s; notes={len(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

