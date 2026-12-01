"""python -m phantomjam.stage6.evaluate --config Configs/stage6/candidates.toml [--out Results/stage6]
                                       [--vs-stage1 U-roll ...] [--stage1-dir Results/stage1] [--stage4-cv-dir Results/stage4/cv]

Canonical Stage-0 replay (vehicle-aware wrapper) of all events with the full-data nets of every config, scores per split
(train / val / dev / test) with the Stage-0 score function, seed ensembles, strict paired event bootstrap vs the Stage-1
per-pair predictions (dev and test) and, when CV fits exist, the leave-one-run-out CV-dev score ("cvdev") of every [cv] config with
paired CV-dev bootstraps against the Stage-4 U-roll CV-dev predictions (reused, not refitted).
Within-vehicle diagnostics (vehicle_diagnostics.csv, vehicle_summary.csv): per (controller, vehicle) mean D vs mean D_hat and
within-vehicle Spearman, for every model and for the U-roll baselines. Incomplete configs / seeds are reported in the notes, never dropped silently.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import compare as cp
from phantomjam.stage0.common import TYPES, jsonable
from phantomjam.stage1.evaluate import KEY, SPLITS, _norm, ensemble, md_table
from phantomjam.stage2.evaluate import load_stage1_preds
from phantomjam.stage4 import folds as F
from phantomjam.stage6 import cv as CV
from phantomjam.stage6 import models as M
from phantomjam.stage6.common import mean_within_spearman, replay_vehicle, vehicle_table
from phantomjam.stage6.sweep import OUT, S1_OUT, load_config

S4_CV = Path(__file__).resolve().parents[3] / "Results" / "stage4" / "cv"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage6/candidates.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage1-dir", default=str(S1_OUT))
    ap.add_argument("--stage4-cv-dir", default=str(S4_CV))
    ap.add_argument("--vs-stage1", action="append", default=None, help="Stage-1 config (repeatable); default U-roll")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out, s1dir, s4cv = Path(a.out), Path(a.stage1_dir), Path(a.stage4_cv_dir)
    vs1 = a.vs_stage1 or ["U-roll"]
    cfg = load_config(a.config)
    notes: list = []
    pairs, events, frame = F.load_inputs()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "cv" / "predictions").mkdir(parents=True, exist_ok=True)
    meta = events[["event_id", "pair_id", "controller_type", "follower_vehicle", "D", "scored", "split"]]
    sets = {name: events[events.split.isin(sp)] for name, sp in SPLITS.items()}
    sets_cv = {"cvdev": sets["dev"]}

    # ------------------------------------------------------------------ full-data predictions
    preds, labels, seeds_of = {}, {}, {}
    entries = {r["id"]: r for r in cfg["runs"]}
    for r in cfg["runs"]:
        for s in r["seeds"]:
            parts = {c: M.load_controller(r, out, c, s) for c in TYPES}
            miss = [c for c, o in parts.items() if o is None]
            if miss:
                notes.append(f"SKIPPED {r['id']} seed {s}: missing fits for {miss}")
                continue
            preds[(r["id"], s)] = _norm(replay_vehicle(M.build_system(r, parts), pairs, events))
            labels[(r["id"], s)] = r["id"]
            seeds_of.setdefault(r["id"], []).append(s)
    ens = {}
    for cid, ss in seeds_of.items():
        ens[(cid, "ens")] = ensemble([preds[(cid, s)] for s in ss])
        labels[(cid, "ens")] = f"{cid} seed-mean ensemble (n={len(ss)})"
    allp = {**preds, **ens}
    for k, p in allp.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left", validate="one_to_one").to_csv(out / "predictions" / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ CV-dev predictions
    folds = F.build_folds(events, frame)
    cvp, cv_seeds = {}, {}
    cv_ids = cfg["cv"].get("configs", [])
    for cid in cv_ids:
        r = entries[cid]
        for s in r["seeds"]:
            p = CV.cv_predictions(r, s, out, folds, pairs, events, notes)
            if p is not None:
                cvp[(cid, s)] = _norm(p)
                cv_seeds.setdefault(cid, []).append(s)
        if cid in cv_seeds:
            cvp[(cid, "ens")] = ensemble([cvp[(cid, s)] for s in cv_seeds[cid]])
        else:
            notes.append(f"CV config {cid}: no complete seed")
    for k, p in cvp.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="inner", validate="one_to_one").to_csv(out / "cv" / "predictions" / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ baselines (read-only)
    base_full, base_cv = {}, {}
    seed_keys = sorted({k[1] for k in allp}, key=str)
    for nm in vs1:
        for sk in seed_keys:
            p = load_stage1_preds(s1dir, nm, sk)
            if p is not None:
                base_full[(nm, sk)] = p
        if not any(k[0] == nm for k in base_full):
            notes.append(f"Stage-1 comparator '{nm}': no prediction files in {s1dir / 'predictions'}")
    cv_base_name = "U-roll"          # Stage-4 CV-dev U-roll predictions are the baseline (not refitted)
    for sk in sorted({k[1] for k in cvp}, key=str):
        p = load_stage1_preds(s4cv, cv_base_name, sk)
        if p is not None:
            base_cv[(cv_base_name, sk)] = p.merge(sets["dev"][KEY], on=KEY, how="inner")
    if cvp and not base_cv:
        notes.append(f"CV baseline {cv_base_name}: no prediction files in {s4cv / 'predictions'}")

    # ------------------------------------------------------------------ scores
    rows = []
    for k, p in allp.items():
        for sname, ev in sets.items():
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            rows.extend(cp.table_rows(labels[k], p.merge(ev[KEY], on=KEY, how="inner"), ev, a.n_boot, extra))
    for k, p in cvp.items():
        extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": "cvdev"}
        rows.extend(cp.table_rows(f"{k[0]} CV-dev (leave-one-run-out)", p.merge(sets["dev"][KEY], on=KEY, how="inner"),
                                  sets["dev"], a.n_boot, extra))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ vehicle diagnostics
    vt = []
    for k, p in allp.items():
        for sname in ("dev", "test"):
            vt.append(vehicle_table(p, sets[sname], labels[k]).assign(config_id=k[0], seed="ensemble" if k[1] == "ens" else k[1], split=sname))
    for k, p in cvp.items():
        vt.append(vehicle_table(p, sets["dev"], f"{k[0]} CV-dev").assign(config_id=k[0], seed="ensemble" if k[1] == "ens" else k[1], split="cvdev"))
    for (nm, sk), p in base_full.items():
        for sname in ("dev", "test"):
            vt.append(vehicle_table(p, sets[sname], f"stage1:{nm}").assign(config_id=f"stage1:{nm}", seed="ensemble" if sk == "ens" else sk, split=sname))
    for (nm, sk), p in base_cv.items():
        vt.append(vehicle_table(p, sets["dev"], f"stage4 CV {nm}").assign(config_id=f"stage4cv:{nm}", seed="ensemble" if sk == "ens" else sk, split="cvdev"))
    vdf = pd.concat(vt, ignore_index=True) if vt else pd.DataFrame()
    vdf.to_csv(out / "vehicle_diagnostics.csv", index=False)
    vsum = []
    if len(vdf):
        for (cfgid, seed, split), g in vdf.groupby(["config_id", "seed", "split"], sort=False):
            vsum.append(mean_within_spearman(g).assign(config_id=cfgid, seed=seed, split=split))
    vsum = pd.concat(vsum, ignore_index=True) if vsum else pd.DataFrame()
    vsum.to_csv(out / "vehicle_summary.csv", index=False)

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

    for cid, ss in seeds_of.items():
        for sk in ss + ["ens"]:
            ma = preds[(cid, sk)] if sk != "ens" else ens[(cid, "ens")]
            for split in ("dev", "test"):
                for nm in vs1:
                    if (nm, sk) in base_full:
                        pb(cid, sk, ma, base_full[(nm, sk)], split, sets[split],
                           f"stage1:{nm} " + ("ensemble" if sk == "ens" else f"seed{sk}"), labels[(cid, sk)])
    for cid in cv_ids:
        for sk in sorted(cv_seeds.get(cid, []), key=str) + (["ens"] if (cid, "ens") in cvp else []):
            if (cv_base_name, sk) in base_cv:
                pb(cid, sk, cvp[(cid, sk)], base_cv[(cv_base_name, sk)], "cvdev", sets["dev"],
                   f"stage4 CV {cv_base_name} " + ("ensemble" if sk == "ens" else f"seed{sk}"), f"{cid} CV-dev")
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
    L = ["# Stage 6 summary (vehicle-conditioned models)", "",
         f"Config: `{a.config}`. Vehicle-aware canonical numpy replay (events_v4), Stage-0 score function, n_boot={a.n_boot} / "
         f"{a.n_boot_paired} (paired). Splits: train, val, dev, test, `cvdev` = out-of-fold dev (stage-4 folds).", ""]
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
    if len(vdf):
        L += ["## Within-vehicle diagnostics (ensembles), ACC-min", ""]
        sel = vdf[(vdf.seed.astype(str) == "ensemble") & (vdf.controller == "ACC-min")]
        L += [md_table(sel, ["split", "config_id", "vehicle", "n_pairs", "mean_D", "mean_Dhat", "bias", "spearman_within"]), ""]
        if len(vsum):
            s2 = vsum[(vsum.seed.astype(str) == "ensemble")]
            L += ["Mean within-vehicle Spearman (ensembles):", "",
                  md_table(s2, ["split", "config_id", "controller", "mean_within_vehicle_spearman"]), ""]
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
