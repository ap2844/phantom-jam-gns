"""python -m phantomjam.stage8.import_eval [--fetch] [--out Results/stage8] [--seeds 0 1 2 3 4]

Local (numpy only). Loads the torch-trained nets exported by stage8/torch_train.py (Results/stage8/runs/<config>/<name>/params.npz,
same layout as stage1/stage6 run dirs), runs the canonical Stage-0 replay + score function and compares with the numpy hand-backprop
results:
  U-roll-T  (stage1 system wrapper)          vs Results/stage1 U-roll         (same seeds, ensemble)
  V-ft-T    (stage6 vehicle-aware wrapper)   vs Results/stage6 V-ft           (same seeds, ensemble)
  V-ft-T    (test)                           vs Inputs/cf_baseline_predictions.json (cf-stability MLP)
Also U-roll-T vs cf (test) and V-ft-T vs U-roll-T. Strict paired event bootstrap (stage0 compare). Nothing under stage0..7 is edited.
--fetch  scp's ~/dl_stage8/out (runs, data checks, logs) from the HPC first (key auth only).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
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
from phantomjam.stage1.train import is_complete as s1_complete, run_dir as s1_run_dir
from phantomjam.stage2.evaluate import load_stage1_preds
from phantomjam.stage4 import folds as F
from phantomjam.stage6 import models as M6
from phantomjam.stage6.common import replay_vehicle

WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage8"
HPC = "siddharth.singh.ug24@10.1.45.201"
KEYFILE = Path.home() / ".ssh" / "id_ed25519_hpc"
VFT_ENTRY = {"id": "V-ft-T", "model": "v-ft"}
REFS = {"U-roll-T": ("U-roll", WORK / "Results" / "stage1"), "V-ft-T": ("V-ft", WORK / "Results" / "stage6")}


def fetch(out: Path) -> None:
    """scp the HPC output directory into out/ (merge; existing files are overwritten by identical remote ones)."""
    tmp = out / "_incoming"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-i", str(KEYFILE), "-o", "BatchMode=yes", "-r", f"{HPC}:dl_stage8/out/.", str(tmp)], check=True)
    subprocess.run(["scp", "-i", str(KEYFILE), "-o", "BatchMode=yes", "-r", f"{HPC}:dl_stage8/logs", str(tmp)], check=False)
    shutil.copytree(tmp, out, dirs_exist_ok=True)
    shutil.rmtree(tmp)


def load_uroll_system(root: Path, seed: int):
    nets = {}
    for c in TYPES:
        d = s1_run_dir(root, "U-roll-T", c, seed)
        if not s1_complete(d):
            return None
        nets[c] = load_net(d)
    return SubhiSystem(nets)


def load_vft_system(root: Path, seed: int):
    parts = {c: M6.load_controller(VFT_ENTRY, root, c, seed) for c in TYPES}
    if any(v is None for v in parts.values()):
        return None
    return M6.build_system(VFT_ENTRY, parts)


def manifests(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((root / "runs").glob("*/*/manifest.json")):
        m = json.loads(p.read_text())
        rows.append({"config_id": m["config_id"], "controller": m["controller"], "vehicle": m.get("vehicle"), "seed": m["seed"],
                     "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"], "best_val_loss": m["best_val_loss"],
                     "wall_time_s": m["wall_time_s"], "torch": m.get("torch_version"), "gpu": m.get("gpu"),
                     "stopped_early": m.get("stopped_early")})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        fetch(out)
    notes: list = []
    pairs, events, _frame = F.load_inputs()
    events = events.reset_index(drop=True)
    meta = events[["event_id", "pair_id", "controller_type", "follower_vehicle", "D", "scored", "split"]]
    sets = {n: events[events.split.isin(sp)] for n, sp in SPLITS.items()}
    (out / "predictions").mkdir(exist_ok=True)

    # ------------------------------------------------------------------ torch nets -> canonical replay
    preds, labels = {}, {}
    for cid, loader, replay in (("U-roll-T", load_uroll_system, replay_events), ("V-ft-T", load_vft_system, replay_vehicle)):
        got = []
        for s in a.seeds:
            sysm = loader(out, s)            # run_dir(root, cid, ...) = root/runs/<cid>/<name>
            if sysm is None:
                notes.append(f"SKIPPED {cid} seed {s}: incomplete fits")
                continue
            preds[(cid, s)] = _norm(replay(sysm, pairs, events))
            labels[(cid, s)] = cid
            got.append(s)
        if got:
            preds[(cid, "ens")] = ensemble([preds[(cid, s)] for s in got])
            labels[(cid, "ens")] = f"{cid} seed-mean ensemble (n={len(got)})"
    # ------------------------------------------------------------------ numpy references (read only)
    ref = {}
    for cid, (nm, d) in REFS.items():
        for s in a.seeds + ["ens"]:
            p = load_stage1_preds(d, nm, s)
            if p is not None:
                ref[(f"{nm}(numpy)", s)] = p
                labels[(f"{nm}(numpy)", s)] = f"{nm} (numpy hand-backprop)" + (" ensemble" if s == "ens" else "")
        if not any(k[0] == f"{nm}(numpy)" for k in ref):
            notes.append(f"numpy reference {nm}: no prediction files in {d / 'predictions'}")
    allp = {**preds, **ref}
    for k, p in preds.items():
        nm = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left", validate="one_to_one").to_csv(out / "predictions" / f"{nm}.csv", index=False)

    # ------------------------------------------------------------------ scores
    rows = []
    for k, p in allp.items():
        for sname, ev in sets.items():
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            rows.extend(cp.table_rows(labels[k], p.merge(ev[KEY], on=KEY, how="inner"), ev, a.n_boot, extra))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ paired bootstraps
    cf, cfinfo = None, {}
    try:
        from phantomjam.stage0 import comparators as cm
        cf, cfinfo = cm.load_cf_baseline(sets["test"])
    except Exception as exc:
        notes.append(f"cf baseline not loaded: {exc}")
    if cf is None:
        notes.append("cf baseline comparison BLOCKED (Inputs/cf_baseline_predictions.json not loaded)")
    paired = []

    def pb(model, mk, a_df, b_df, split, comp_label):
        ev = sets[split]
        ent = {"model": labels.get(mk, str(mk)), "model_config": mk[0], "seed": "ensemble" if mk[1] == "ens" else mk[1],
               "comparator": comp_label, "split": split, "comparison": model}
        try:
            req = cp.required_events(ev)[KEY]
            res = cp.paired_bootstrap(ev, a_df.merge(req, on=KEY, how="inner"), b_df.merge(req, on=KEY, how="inner"),
                                      ent["model"], comp_label, n_boot=a.n_boot_paired)
            ent.update(groups=res["groups"], n_boot=res["n_boot"], bootstrap_seed=res["seed"], status="ok")
        except cp.PairedKeyError as exc:
            ent.update(status="UNAVAILABLE", reason=str(exc))
        paired.append(ent)

    seeds_present = sorted({k[1] for k in preds}, key=lambda s: (s == "ens", str(s)))
    for sk in seeds_present:
        for cid, (nm, _d) in REFS.items():
            if (cid, sk) not in preds:
                continue
            for split in ("dev", "test"):
                if (f"{nm}(numpy)", sk) in ref:
                    pb(f"{cid} vs numpy {nm}", (cid, sk), preds[(cid, sk)], ref[(f"{nm}(numpy)", sk)], split,
                       f"{nm} (numpy) " + ("ensemble" if sk == "ens" else f"seed{sk}"))
            if cf is not None:
                pb(f"{cid} vs cf", (cid, sk), preds[(cid, sk)], _norm(cf), "test", "cf_stability_mlp_unconstrained (supplied)")
        if ("V-ft-T", sk) in preds and ("U-roll-T", sk) in preds:
            for split in ("dev", "test"):
                pb("V-ft-T vs U-roll-T", ("V-ft-T", sk), preds[("V-ft-T", sk)], preds[("U-roll-T", sk)], split,
                   "U-roll-T " + ("ensemble" if sk == "ens" else f"seed{sk}"))
    (out / "paired_bootstrap.json").write_text(json.dumps(jsonable(paired), indent=1, allow_nan=False), encoding="utf-8")
    prow = []
    for e in paired:
        for g, r in (e.get("groups") or {}).items():
            prow.append({"comparison": e["comparison"], "model_config": e["model_config"], "seed": e["seed"],
                         "comparator": e["comparator"], "split": e["split"], "group": g, "n_pairs": r["n_pairs"],
                         "spearman_model": r["spearman_a"], "spearman_comp": r["spearman_b"],
                         "spearman_diff": r["spearman_diff"], "spearman_diff_lo": r["spearman_diff_lo"],
                         "spearman_diff_hi": r["spearman_diff_hi"], "mae_diff": r["mae_diff"],
                         "mae_diff_lo": r["mae_diff_lo"], "mae_diff_hi": r["mae_diff_hi"]})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "paired_summary.csv", index=False)

    # ------------------------------------------------------------------ agreement table (seed spread)
    ok = summary[summary.score_status.astype(str).eq("available")] if len(summary) else summary
    comp_rows = []
    for tcid, (nm, _d) in REFS.items():
        ncid = f"{nm}(numpy)"
        for split in ("dev", "test"):
            for g in ("overall", "human", "ACC-min", "ACC-max"):
                sel = lambda c: ok[(ok.config_id == c) & (ok.split == split) & (ok.group == g) & (ok.seed.astype(str) != "ensemble")]
                t, n = sel(tcid), sel(ncid)
                if t.empty or n.empty:
                    continue
                te = ok[(ok.config_id == tcid) & (ok.split == split) & (ok.group == g) & (ok.seed.astype(str) == "ensemble")]
                ne = ok[(ok.config_id == ncid) & (ok.split == split) & (ok.group == g) & (ok.seed.astype(str) == "ensemble")]
                comp_rows.append({
                    "pair": f"{tcid} vs {ncid}", "split": split, "group": g, "n_seeds_torch": len(t), "n_seeds_numpy": len(n),
                    "spearman_torch_mean": t.spearman.mean(), "spearman_torch_min": t.spearman.min(), "spearman_torch_max": t.spearman.max(),
                    "spearman_numpy_mean": n.spearman.mean(), "spearman_numpy_min": n.spearman.min(), "spearman_numpy_max": n.spearman.max(),
                    "spearman_mean_diff": t.spearman.mean() - n.spearman.mean(),
                    "within_numpy_seed_range": bool(n.spearman.min() <= t.spearman.mean() <= n.spearman.max()),
                    "mae_torch_mean": t.mae.mean(), "mae_numpy_mean": n.mae.mean(), "mae_mean_diff": t.mae.mean() - n.mae.mean(),
                    "ens_spearman_torch": float(te.spearman.iloc[0]) if len(te) else np.nan,
                    "ens_spearman_numpy": float(ne.spearman.iloc[0]) if len(ne) else np.nan})
    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(out / "agreement.csv", index=False)
    # per-pair agreement of D_hat (seed-matched torch vs numpy)
    dh = []
    for cid, (nm, _d) in REFS.items():
        for s in seeds_present:
            if (cid, s) in preds and (f"{nm}(numpy)", s) in ref:
                m = preds[(cid, s)][KEY + ["D_hat"]].merge(ref[(f"{nm}(numpy)", s)][KEY + ["D_hat"]], on=KEY, suffixes=("_t", "_n"))
                m = m[np.isfinite(m.D_hat_t) & np.isfinite(m.D_hat_n)]
                if len(m) > 2:
                    dh.append({"config": cid, "seed": "ensemble" if s == "ens" else s, "n": len(m),
                               "pearson_Dhat": float(np.corrcoef(m.D_hat_t, m.D_hat_n)[0, 1]),
                               "mean_abs_diff_Dhat": float(np.mean(np.abs(m.D_hat_t - m.D_hat_n)))})
    ddf = pd.DataFrame(dh)
    ddf.to_csv(out / "dhat_agreement.csv", index=False)
    man = manifests(out)
    man.to_csv(out / "fit_manifests.csv", index=False)

    # ------------------------------------------------------------------ report
    L = ["# Stage 8 report: independent PyTorch verification", "",
         "Torch (autograd) U-roll-T / V-ft-T trained on the HPC; exported weights replayed locally with the canonical numpy replay "
         f"(events_v4, Stage-0 score function; n_boot={a.n_boot} / {a.n_boot_paired} paired). Numpy references = Stage-1 U-roll and Stage-6 V-ft "
         "per-pair predictions (not refitted).", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    if len(man):
        g = man.groupby("config_id").agg(fits=("seed", "size"), wall_h=("wall_time_s", lambda s: s.sum() / 3600),
                                         epochs_mean=("epochs_run", "mean")).reset_index()
        L += ["## Fits", "", md_table(g, ["config_id", "fits", "wall_h", "epochs_mean"]), "",
              f"torch {man.torch.dropna().iloc[0] if man.torch.notna().any() else '?'}, GPU {man.gpu.dropna().iloc[0] if man.gpu.notna().any() else '?'}", ""]
    if len(cdf):
        L += ["## Agreement of seed-level Spearman / MAE (torch vs numpy)", "",
              "within_numpy_seed_range: torch seed-mean Spearman lies inside [min,max] of the numpy seeds.", ""]
        for split in ("dev", "test"):
            L += [f"### {split}", "", md_table(cdf[cdf.split == split], ["pair", "group", "spearman_torch_mean", "spearman_torch_min",
                  "spearman_torch_max", "spearman_numpy_mean", "spearman_numpy_min", "spearman_numpy_max", "spearman_mean_diff",
                  "within_numpy_seed_range", "mae_torch_mean", "mae_numpy_mean", "ens_spearman_torch", "ens_spearman_numpy"],
                  {"mae_torch_mean": "{:.4f}", "mae_numpy_mean": "{:.4f}"}), ""]
    if len(ddf):
        L += ["## Per-pair D_hat agreement (seed-matched torch vs numpy)", "", md_table(ddf, ["config", "seed", "n", "pearson_Dhat", "mean_abs_diff_Dhat"],
                                                                                       {"mean_abs_diff_Dhat": "{:.4f}"}), ""]
    if len(pdf):
        L += ["## Paired event bootstrap (model - comparator), ensembles", ""]
        e = pdf[(pdf.seed.astype(str) == "ensemble") & (pdf.group == "overall")]
        L += [md_table(e, ["comparison", "split", "comparator", "spearman_model", "spearman_comp", "spearman_diff",
                           "spearman_diff_lo", "spearman_diff_hi", "mae_diff", "mae_diff_lo", "mae_diff_hi"],
                       {"mae_diff": "{:.4f}", "mae_diff_lo": "{:.4f}", "mae_diff_hi": "{:.4f}"}), ""]
    (out / "STAGE8_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
