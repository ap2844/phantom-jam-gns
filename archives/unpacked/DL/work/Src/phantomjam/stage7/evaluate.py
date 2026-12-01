"""python -m phantomjam.stage7.evaluate --config Configs/stage7/controls.toml [--out Results/stage7]

Canonical Stage-0 replay (vehicle-aware wrapper; one net per type shared by all four vehicles) of all events with the U-ft /
U-ft-x4 full-data nets; scores per split (train/val/dev/test) + CV-dev ("cvdev") from Stage-7 CV fits; paired event bootstrap of every
config vs Stage-1 U-roll (dev/test; Results/stage1/predictions), vs Stage-6 V-ft (Results/stage6/predictions) and, for CV-dev, vs
Stage-4 CV U-roll and Stage-6 CV V-ft (Results/stage6/cv/predictions). Missing V-ft predictions are noted and skipped.
Also writes steps.csv: gradient steps per type for U-ft / U-ft-x4 and V-ft (V-ft = sum over its 4 vehicle nets).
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
from phantomjam.stage6 import cv as CV6
from phantomjam.stage6 import train as T6
from phantomjam.stage6.common import VEHICLES, replay_vehicle
from phantomjam.stage7 import cv as CV
from phantomjam.stage7.common import OUT, S1_OUT, S4_CV, S6_OUT, load_config, load_type_system, run_name


def _manifest(d: Path):
    f = d / "manifest.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def step_table(cfg: dict, out: Path, s6: Path, folds: list) -> pd.DataFrame:
    """Gradient steps per (kind, config, controller, seed [, fold]) for U-ft* (one net) and V-ft (sum of 4 vehicle nets).
    steps = epochs_run x steps_per_epoch (epochs_run counts every epoch actually trained, incl. patience epochs)."""
    rows = []
    for r in cfg["runs"]:
        spe = int(r["steps_per_epoch"])
        for c in r["controllers"]:
            for s in r["seeds"]:
                m = _manifest(T6.run_dir(out, r["id"], run_name(c, s)))
                if m:
                    rows.append({"kind": "full", "config_id": r["id"], "controller": c, "seed": s, "nets": 1,
                                 "epochs_run": m["epochs_run"], "steps": m["epochs_run"] * spe,
                                 "steps_to_best": m["best_epoch"] * spe, "max_steps": int(r["max_epochs"]) * spe})
    for c in TYPES:
        for s in range(5):
            ms = [_manifest(T6.run_dir(s6, "V-ft", T6.slot_name(c, v, s))) for v in VEHICLES]
            if all(ms):
                rows.append({"kind": "full", "config_id": "V-ft", "controller": c, "seed": s, "nets": 4,
                             "epochs_run": sum(m["epochs_run"] for m in ms),
                             "steps": sum(m["epochs_run"] * int(m["config"]["steps_per_epoch"]) for m in ms),
                             "steps_to_best": sum(m["best_epoch"] * int(m["config"]["steps_per_epoch"]) for m in ms),
                             "max_steps": sum(int(m["config"]["max_epochs"]) * int(m["config"]["steps_per_epoch"]) for m in ms)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage7/controls.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage1-dir", default=str(S1_OUT))
    ap.add_argument("--stage4-cv-dir", default=str(S4_CV))
    ap.add_argument("--stage6-dir", default=str(S6_OUT))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out, s1dir, s4cv, s6 = Path(a.out), Path(a.stage1_dir), Path(a.stage4_cv_dir), Path(a.stage6_dir)
    cfg = load_config(a.config)
    notes: list = []
    pairs, events, frame = F.load_inputs()
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "cv" / "predictions").mkdir(parents=True, exist_ok=True)
    meta = events[["event_id", "pair_id", "controller_type", "follower_vehicle", "D", "scored", "split"]]
    sets = {name: events[events.split.isin(sp)] for name, sp in SPLITS.items()}

    # ------------------------------------------------------------------ full-data predictions
    preds, labels, seeds_of = {}, {}, {}
    for r in cfg["runs"]:
        for s in r["seeds"]:
            sysm = load_type_system(r, out, TYPES, s)
            if sysm is None:
                notes.append(f"SKIPPED {r['id']} seed {s}: missing fits")
                continue
            preds[(r["id"], s)] = _norm(replay_vehicle(sysm, pairs, events))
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
        r = next(x for x in cfg["runs"] if x["id"] == cid)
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
    seed_keys = sorted({k[1] for k in allp}, key=str)
    base = {"full": {}, "cv": {}}
    for nm, d_full, d_cv in (("U-roll", s1dir, s4cv), ("V-ft", s6, s6 / "cv")):
        for sk in seed_keys:
            p = load_stage1_preds(d_full, nm, sk)
            if p is not None:
                base["full"][(nm, sk)] = p
        for sk in sorted({k[1] for k in cvp}, key=str):
            p = load_stage1_preds(d_cv, nm, sk)
            if p is not None:
                base["cv"][(nm, sk)] = p.merge(sets["dev"][KEY], on=KEY, how="inner")
        if not any(k[0] == nm for k in base["full"]):
            notes.append(f"Full-data comparator '{nm}': no prediction files in {d_full / 'predictions'} (comparison skipped)")
        if cvp and not any(k[0] == nm for k in base["cv"]):
            notes.append(f"CV comparator '{nm}': no prediction files in {d_cv / 'predictions'} (comparison skipped)")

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
    for kind, sp_list in (("full", ("dev", "test")), ("cv", ("cvdev",))):      # reference rows: comparator ensembles
        for (nm, sk), p in base[kind].items():
            if sk != "ens":
                continue
            for sname in sp_list:
                ev = sets["dev" if sname == "cvdev" else sname]
                rows.extend(cp.table_rows(f"reference {nm} ensemble ({kind})", p.merge(ev[KEY], on=KEY, how="inner"), ev,
                                          a.n_boot, {"config_id": f"ref:{nm}", "seed": "ensemble", "split": sname}))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ paired bootstraps
    paired = []

    def pb(model_cfg, sk, a_df, b_df, split, ev, comp_label, model_label, comp_id):
        ent = {"model": model_label, "model_config": model_cfg, "seed": "ensemble" if sk == "ens" else sk,
               "comparator": comp_label, "comparator_id": comp_id, "split": split}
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
                for nm in ("U-roll", "V-ft"):
                    if (nm, sk) in base["full"]:
                        pb(cid, sk, ma, base["full"][(nm, sk)], split, sets[split],
                           f"{nm} " + ("ensemble" if sk == "ens" else f"seed{sk}"), labels[(cid, sk)], nm)
    for cid in cv_ids:
        for sk in sorted(cv_seeds.get(cid, []), key=str) + (["ens"] if (cid, "ens") in cvp else []):
            for nm in ("U-roll", "V-ft"):
                if (nm, sk) in base["cv"]:
                    pb(cid, sk, cvp[(cid, sk)], base["cv"][(nm, sk)], "cvdev", sets["dev"],
                       f"CV {nm} " + ("ensemble" if sk == "ens" else f"seed{sk}"), f"{cid} CV-dev", nm)
    (out / "paired_bootstrap.json").write_text(json.dumps(jsonable(paired), indent=1, allow_nan=False), encoding="utf-8")
    prow = []
    for e in paired:
        for g, r in (e.get("groups") or {}).items():
            prow.append({"model_config": e["model_config"], "seed": e["seed"], "comparator": e["comparator_id"], "split": e["split"],
                         "group": g, "n_pairs": r["n_pairs"], "spearman_model": r["spearman_a"], "spearman_comp": r["spearman_b"],
                         "spearman_diff": r["spearman_diff"], "spearman_diff_lo": r["spearman_diff_lo"],
                         "spearman_diff_hi": r["spearman_diff_hi"], "mae_diff": r["mae_diff"],
                         "mae_diff_lo": r["mae_diff_lo"], "mae_diff_hi": r["mae_diff_hi"]})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "paired_summary.csv", index=False)

    # ------------------------------------------------------------------ gradient steps
    st = step_table(cfg, out, s6, folds)
    st.to_csv(out / "steps.csv", index=False)
    st_sum = (st.groupby(["config_id", "controller"]).agg(n_seeds=("seed", "nunique"), nets=("nets", "first"),
              steps_mean=("steps", "mean"), steps_to_best_mean=("steps_to_best", "mean"), max_steps=("max_steps", "first")).reset_index()
              if len(st) else st)
    if len(st_sum):
        st_sum.to_csv(out / "steps_summary.csv", index=False)

    # ------------------------------------------------------------------ markdown
    L = ["# Stage 7 summary (U-ft controls for V-ft)", "",
         f"Config: `{a.config}`. n_boot={a.n_boot} / {a.n_boot_paired} (paired). `cvdev` = out-of-fold dev (stage-4 folds).", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    L += ["## Gradient steps per controller type (mean over seeds; V-ft = 4 vehicle nets summed)", ""]
    if len(st_sum):
        L += [md_table(st_sum, list(st_sum.columns), {"steps_mean": "{:.0f}", "steps_to_best_mean": "{:.0f}"}), ""]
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
        agg = agg.merge(e.rename(columns={"spearman": "ens_spearman", "mae": "ens_mae"}), on=["config_id", "group"], how="outer")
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
