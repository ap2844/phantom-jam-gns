"""python -m phantomjam.stage4.evaluate --config Configs/stage4/candidates.toml [--out Results/stage4]
                                       [--vs-stage1 U-roll ...] [--stage1-dir Results/stage1]

Canonical Stage-0 replay of all events with the full-data nets of every `full_fit` config (train / val / dev / test
scores, seed ensembles, strict paired event bootstrap vs the Stage-1 per-pair predictions) PLUS the leave-one-run-out
CV-dev score ("cvdev", 150 scored dev pairs, out-of-fold) of every config in the [cv] section and paired CV-dev
bootstraps of each CV config against the first one (the baseline, normally U-roll). Nothing is dropped:
incomplete CV configs/seeds are reported in the notes and skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import compare as cp
from phantomjam.stage0.common import TYPES, jsonable
from phantomjam.stage0.nets import SubhiSystem
from phantomjam.stage0.replay_np import replay_events
from phantomjam.stage1.evaluate import KEY, SPLITS, _norm, ensemble, load_net, md_table
from phantomjam.stage2.evaluate import load_stage1_preds
from phantomjam.stage4 import cv as CV
from phantomjam.stage4 import folds as F
from phantomjam.stage4.sweep import OUT, load_config
from phantomjam.stage4.train import is_complete, run_dir

WORK = Path(__file__).resolve().parents[3]
S1_OUT = WORK / "Results" / "stage1"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage4/candidates.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage1-dir", default=str(S1_OUT))
    ap.add_argument("--vs-stage1", action="append", default=None, help="Stage-1 config name (repeatable); default U-roll")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out, s1dir = Path(a.out), Path(a.stage1_dir)
    vs1 = a.vs_stage1 or ["U-roll"]
    cfg = load_config(a.config)
    notes: list = []
    pairs, events, frame = F.load_inputs()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    meta = events[["event_id", "pair_id", "controller_type", "D", "scored", "split"]]
    sets = {name: events[events.split.isin(sp)] for name, sp in SPLITS.items()}

    preds, labels, seeds_of = {}, {}, {}
    for r in cfg["runs"]:
        if not r["full_fit"]:
            continue
        for s in r["seeds"]:
            if not all(is_complete(run_dir(out, r["id"], c, s)) for c in TYPES):
                notes.append(f"SKIPPED {r['id']} seed {s}: missing full-data controller nets")
                continue
            sysm = SubhiSystem({c: load_net(run_dir(out, r["id"], c, s)) for c in TYPES})
            preds[(r["id"], s)] = _norm(replay_events(sysm, pairs, events))
            labels[(r["id"], s)] = r["id"]
            seeds_of.setdefault(r["id"], []).append(s)
    ens = {}
    for cid, ss in seeds_of.items():
        ens[(cid, "ens")] = ensemble([preds[(cid, s)] for s in ss])
        labels[(cid, "ens")] = f"{cid} seed-mean ensemble (n={len(ss)})"

    # ------------------------------------------------------------------ CV-dev predictions
    folds = F.build_folds(events, frame)
    cvp, cv_seeds = {}, {}
    cv_ids = cfg["cv"].get("configs", [])
    for cid in cv_ids:
        r = next(x for x in cfg["runs"] if x["id"] == cid)
        for s in r["seeds"]:
            p = CV.cv_predictions(cid, s, out, folds, pairs, events, notes)
            if p is not None:
                cvp[(cid, s)] = _norm(p)
                cv_seeds.setdefault(cid, []).append(s)
        if cid in cv_seeds:
            cvp[(cid, "ens")] = ensemble([cvp[(cid, s)] for s in cv_seeds[cid]])
        else:
            notes.append(f"CV config {cid}: no complete seed")
    cv_dev = sets["dev"]

    allp = {**preds, **{k: v for k, v in ens.items()}}
    for k, p in allp.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left", validate="one_to_one").to_csv(out / "predictions" / f"{name}.csv", index=False)
    (out / "cv" / "predictions").mkdir(parents=True, exist_ok=True)
    for k, p in cvp.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="inner", validate="one_to_one").to_csv(out / "cv" / "predictions" / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ scores
    rows = []
    for k, p in allp.items():
        for sname, ev in sets.items():
            sp = p.merge(ev[KEY], on=KEY, how="inner")
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            rows.extend(cp.table_rows(labels[k], sp, ev, a.n_boot, extra))
    for k, p in cvp.items():
        extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": "cvdev"}
        rows.extend(cp.table_rows(f"{k[0]} CV-dev (leave-one-run-out)", p.merge(cv_dev[KEY], on=KEY, how="inner"),
                                  cv_dev, a.n_boot, extra))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ paired bootstraps
    paired = []

    def pb(model_cfg, sk, a_df, b_df, split, ev, comp_label, model_label):
        ent = {"model": model_label, "model_config": model_cfg, "seed": "ensemble" if sk == "ens" else sk,
               "comparator": comp_label, "split": split}
        try:
            req = cp.required_events(ev)[KEY]
            res = cp.paired_bootstrap(ev, a_df.merge(req, on=KEY, how="inner"), b_df.merge(req, on=KEY, how="inner"),
                                      model_label, comp_label, n_boot=a.n_boot_paired)
            ent.update(groups=res["groups"], n_boot=res["n_boot"], bootstrap_seed=res["seed"], status="ok")
        except cp.PairedKeyError as exc:
            ent.update(status="UNAVAILABLE", reason=str(exc))
        paired.append(ent)

    s1_cache = {}
    for cid, ss in seeds_of.items():
        for sk in ss + ["ens"]:
            ma = preds[(cid, sk)] if sk != "ens" else ens[(cid, "ens")]
            for split in ("dev", "test"):
                for nm in vs1:
                    if (nm, sk) not in s1_cache:
                        s1_cache[(nm, sk)] = load_stage1_preds(s1dir, nm, sk)
                    sp1 = s1_cache[(nm, sk)]
                    if sp1 is not None:
                        pb(cid, sk, ma, sp1, split, sets[split], f"stage1:{nm} " + ("ensemble" if sk == "ens" else f"seed{sk}"),
                           labels[(cid, sk)])
    for nm in vs1:
        if not any(v is not None for (n_, _), v in s1_cache.items() if n_ == nm):
            notes.append(f"Stage-1 comparator '{nm}': no prediction files in {s1dir / 'predictions'} (comparison skipped)")
    if len(cv_ids) > 1:
        base = cv_ids[0]
        for cid in cv_ids[1:]:
            for sk in sorted(cv_seeds.get(cid, []), key=str) + (["ens"] if (cid, "ens") in cvp else []):
                if (base, sk) in cvp:
                    pb(cid, sk, cvp[(cid, sk)], cvp[(base, sk)], "cvdev", cv_dev,
                       f"{base} CV-dev " + ("ensemble" if sk == "ens" else f"seed{sk}"), f"{cid} CV-dev")
    (out / "paired_bootstrap.json").write_text(json.dumps(jsonable(paired), indent=1, allow_nan=False), encoding="utf-8")
    prow = []
    for e in paired:
        for g, r in (e.get("groups") or {}).items():
            prow.append({"model_config": e["model_config"], "seed": e["seed"], "comparator": e["comparator"],
                         "split": e["split"], "group": g, "n_pairs": r["n_pairs"],
                         "spearman_model": r["spearman_a"], "spearman_comp": r["spearman_b"],
                         "spearman_diff": r["spearman_diff"], "spearman_diff_lo": r["spearman_diff_lo"],
                         "spearman_diff_hi": r["spearman_diff_hi"], "mae_diff": r["mae_diff"],
                         "mae_diff_lo": r["mae_diff_lo"], "mae_diff_hi": r["mae_diff_hi"]})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "paired_summary.csv", index=False)

    # ------------------------------------------------------------------ markdown
    L = ["# Stage 4 summary (C1 event loss + D1 leave-one-run-out CV)", "",
         f"Config: `{a.config}`. Canonical numpy replay (events_v4), Stage-0 score function, n_boot={a.n_boot} / "
         f"{a.n_boot_paired} (paired). Splits: train, val, dev, test; `cvdev` = out-of-fold dev (fold table: "
         "`cv/fold_table.csv`; human and ACC-max use blocked leave-one-event-out, see folds.py).",
         "With lambda_D > 0 the dev events are TRAINING TARGETS: use `cvdev` (not `dev`) for model selection.", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    ok = summary[summary.score_status.astype(str).eq("available")] if len(summary) else summary
    for sname in ("dev", "cvdev", "test"):
        if not len(ok) or not (ok.split == sname).any():
            continue
        L += [f"## Seed-mean of per-seed scores, split = {sname}", ""]
        per = ok[(ok.split == sname) & (ok.seed.astype(str) != "ensemble")]
        agg = (per.groupby(["config_id", "group"], sort=False)
               .agg(n_seeds=("seed", "nunique"), spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
                    spearman_max=("spearman", "max"), mae_mean=("mae", "mean")).reset_index())
        e = ok[(ok.split == sname) & (ok.seed.astype(str) == "ensemble")][["config_id", "group", "spearman", "mae"]]
        agg = agg.merge(e.rename(columns={"spearman": "ens_spearman", "mae": "ens_mae"}), on=["config_id", "group"], how="left")
        for g in ("overall", "human", "ACC-min", "ACC-max"):
            L += [f"### {g}", "", md_table(agg[agg.group == g], ["config_id", "n_seeds", "spearman_mean", "spearman_min",
                                                               "spearman_max", "mae_mean", "ens_spearman", "ens_mae"],
                                           {"mae_mean": "{:.4f}", "ens_mae": "{:.4f}"}), ""]
    L += ["## Paired bootstrap, pooled (model - comparator)", ""]
    if len(pdf):
        L += [md_table(pdf[pdf.group == "overall"],
                       ["model_config", "seed", "comparator", "split", "n_pairs", "spearman_diff", "spearman_diff_lo",
                        "spearman_diff_hi", "mae_diff", "mae_diff_lo", "mae_diff_hi"],
                       {"mae_diff": "{:+.4f}", "mae_diff_lo": "{:+.4f}", "mae_diff_hi": "{:+.4f}"}), ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"evaluate done in {time.time() - t0:.0f}s: {len(summary)} score rows, {len(paired)} paired comparisons; notes={len(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
