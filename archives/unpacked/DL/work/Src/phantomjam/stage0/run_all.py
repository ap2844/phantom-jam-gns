"""Stage 0 / 0B entry point:  python -m phantomjam.stage0.run_all [--rebuild-data] [--n-boot N]

Idempotent and deterministic (bootstrap seed 0). Torch-free. Writes only under Results/stage0/
(and Data/processed/astazero/ when --rebuild-data is given).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import audit, checkpoint_audit, comparators as cm, compare as cp, idm_check, reconcile
from phantomjam.stage0 import s1_data, subhi_data
from phantomjam.stage0.common import (CKPT_DIR, DL, INPUTS, OUT, SEEDS, TYPES, WORK, SUB, SUB_MODELS, jsonable,
                                      log_handoff, now_iso, sha256, write_json)
from phantomjam.stage0.nets import MonotoneNet, SubhiSystem
from phantomjam.stage0.ptload import load_pt
from phantomjam.stage0.replay_np import replay_events

PRED_DIR = OUT / "predictions"


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure `failed`/`failure_reason` exist (a non-finite D_hat counts as failed)."""
    df = df.copy()
    if "failed" not in df:
        df["failed"] = ~np.isfinite(df["D_hat"].to_numpy(float))
    if "failure_reason" not in df:
        df["failure_reason"] = np.where(df["failed"], "non-finite or missing prediction", "")
    return df


def build_systems() -> dict:
    out = {}
    for s in SEEDS:
        nets = {c: MonotoneNet(load_pt(CKPT_DIR / f"{c}_seed_{s}.pt")["model_state_dict"]) for c in TYPES}
        out[s] = SubhiSystem(nets)
    return out


def ensemble(preds: dict) -> pd.DataFrame:
    """Mean D_hat over seeds; NaN if any seed is NaN (no silent averaging over survivors)."""
    base = preds[SEEDS[0]][["event_id", "pair_id"]].copy()
    stack = np.stack([preds[s].D_hat.to_numpy(float) for s in SEEDS])
    base["D_hat"] = stack.mean(0)                       # NaN propagates
    for col in ("failed", "non_positive_gap", "still_falling"):
        base[col] = np.stack([preds[s][col].to_numpy(bool) for s in SEEDS]).any(0)
    base["failure_reason"] = ["; ".join(sorted({preds[s].failure_reason.iloc[i] for s in SEEDS} - {""}))
                              for i in range(len(base))]
    for col in ("speed_rmse", "gap_rmse"):
        base[col] = np.stack([preds[s][col].to_numpy(float) for s in SEEDS]).mean(0)
    return base


def save_pred(name: str, df: pd.DataFrame, test: pd.DataFrame) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    meta = test[["event_id", "pair_id", "controller_type", "D", "scored", "split"]]
    out = meta.merge(df, on=["event_id", "pair_id"], how="left", validate="one_to_one")
    out.to_csv(PRED_DIR / f"{name}.csv", index=False)


def md_table(df: pd.DataFrame, cols: list, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    L = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                f = "{:.0f}" if c.startswith("n_") else fmt.get(c, "{:.3f}")
                cells.append("" if not np.isfinite(v) else f.format(v))
            else:
                cells.append("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-data", action="store_true", help="re-run load_openacc + events_v4 under the Results guard")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cmdline = "python -m phantomjam.stage0.run_all " + " ".join(sys.argv[1:] if argv is None else argv)

    # ---------------------------------------------------------------- S1
    s1 = {}
    if args.rebuild_data or not (s1_data.PAIRS.exists() and s1_data.EVENTS.exists()):
        s1["rebuild"] = s1_data.rebuild()
    prev = OUT / "s1_data_verification.json"
    if "rebuild" not in s1 and prev.exists():
        s1["rebuild"] = json.loads(prev.read_text()).get("rebuild", {})
    s1["verify"] = s1_data.verify()
    write_json(prev, s1)
    print("S1 ok:", s1["verify"]["pair_rows"], "pair rows,", s1["verify"]["chunks"], "chunks")

    pairs = pd.read_parquet(s1_data.PAIRS)
    events = pd.read_parquet(s1_data.EVENTS)
    test = events[events.split == "test"].reset_index(drop=True)
    datasets = subhi_data.build_datasets(pairs)

    # ---------------------------------------------------------------- S2
    rec = reconcile.reconcile()
    reconcile.write(rec)
    print("S2 ok:", rec["counts"], "explicit identical:", rec["explicit_all_identical"])

    # ---------------------------------------------------------------- S3
    ck = checkpoint_audit.audit(pairs, datasets)
    write_json(OUT / "checkpoint_audit.json", ck)
    print("S3 ok: max val-loss rel err", ck["summary"]["max_val_total_rel_error"])

    # ---------------------------------------------------------------- S4/S5 predictions
    systems = build_systems()
    preds = {}
    for s in SEEDS:
        p = replay_events(systems[s], pairs, test)
        preds[s] = p
        save_pred(f"subhi_monotone_seed{s}", p, test)
    ens = ensemble(preds)
    save_pred("subhi_monotone_ensemble_mean5", ens, test)

    fit = cm.fit_simple_baselines(events)
    bl = {k: _norm(v) for k, v in cm.predict_simple_baselines(test, fit).items()}
    sb12 = cm.subhi_baselines12()
    bl_check = {k: cm.compare_pred_frames(bl[k], sb12[k]) for k in bl}
    b3, b3chk = cm.load_subhi_dhat("baseline3", test)
    b4, b4chk = cm.load_subhi_dhat("baseline4", test)
    idm_res = idm_check.run(pairs, events, datasets)
    arrays = idm_res.pop("_arrays")
    idm, _ = idm_check.load_params()
    can_idm = replay_events(idm_check.IDMSystem(idm, np.float32), pairs, test)
    cf, cfinfo = cm.load_cf_baseline(test)

    comps = {"baseline1_type_only (refit)": bl["baseline1_type_only"],
             "baseline2_short_gap (refit)": bl["baseline2_short_gap"],
             "subhi_baseline3_idm (stored, Subhi simulator)": _norm(b3),
             "subhi_baseline4_idm_ar1 (stored, Subhi simulator)": _norm(b4)}
    if cf is not None:
        comps["cf_stability_mlp_unconstrained (supplied)"] = _norm(cf)
    extra_comps = {"subhi_idm_params_canonical_replay (float32)": _norm(can_idm)}
    for name, df in {"baseline1_type_only_refit": bl["baseline1_type_only"], "baseline2_short_gap_refit": bl["baseline2_short_gap"],
                     "subhi_baseline3_idm_stored": b3, "subhi_baseline4_idm_ar1_stored": b4,
                     "subhi_idm_params_canonical_replay_f32": can_idm}.items():
        save_pred(name, df, test)
    if cf is not None:
        save_pred("cf_stability_mlp_unconstrained_supplied", cf, test)

    # ---------------------------------------------------------------- comparison table
    rows = []
    systems_pred = {f"subhi_monotone_seed{s}": preds[s] for s in SEEDS}
    systems_pred["subhi_monotone_ensemble_mean5 (SECONDARY)"] = ens
    for name, p in systems_pred.items():
        for r in cp.table_rows(name, p, test, args.n_boot, {"kind": "rerun: canonical numpy replay of Subhi checkpoints (this work)"}):
            rows.append(r)
    kinds = {"baseline1_type_only (refit)": "refit (assess.fit_simple_baselines port); equals Subhi's stored baselines_12",
             "baseline2_short_gap (refit)": "refit (assess.fit_simple_baselines port); equals Subhi's stored baselines_12",
             "subhi_baseline3_idm (stored, Subhi simulator)": "stored per-pair D_hat from Subhi's own simulator (recorded start level)",
             "subhi_baseline4_idm_ar1 (stored, Subhi simulator)": "stored per-pair D_hat from Subhi's own simulator, 20-seed mean (innovation-sigma convention)",
             "cf_stability_mlp_unconstrained (supplied)": "supplied per-pair predictions (Siddharth, HPC)"}
    for name, p in comps.items():
        rows.extend(cp.table_rows(name, p, test, args.n_boot, {"kind": kinds[name]}))
    for name, p in extra_comps.items():
        rows.extend(cp.table_rows(name, p, test, args.n_boot, {"kind": "rerun: Subhi IDM parameters through canonical replay (this work)"}))
    if cf is None:
        rows.append({"model": "cf_stability_mlp_unconstrained", "group": "overall", "kind": "BLOCKED",
                     "score_status": f"BLOCKED: needs {cfinfo['needed_file']} (copy from HPC {cfinfo['copy_from_hpc']})"})
    refs = cm.stored_references()
    for r in refs["rows"]:
        rows.append({**r, "kind": "stored, not rerun (unpaired aggregate from Siddharth's results)",
                     "score_status": "stored, not rerun"})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison_table.csv", index=False)

    # ---------------------------------------------------------------- paired bootstrap
    pb = {"definition": "paired event bootstrap (whole events resampled within vehicle x setting strata, seed 0, "
                        f"n_boot={args.n_boot}); differences are model - comparator; strict key/finite checks",
          "comparisons": []}
    models = {**{f"subhi_monotone_seed{s}": preds[s] for s in SEEDS}, "subhi_monotone_ensemble_mean5": ens}
    for mname, mp in models.items():
        for cname, cpred in {**comps, **extra_comps}.items():
            entry = {"model": mname, "comparator": cname}
            try:
                entry.update(cp.paired_bootstrap(test, _norm(mp), cpred, mname, cname, n_boot=args.n_boot))
                entry["status"] = "ok"
            except cp.PairedKeyError as exc:
                entry.update(status="UNAVAILABLE", reason=str(exc))
            pb["comparisons"].append(entry)
        if cf is None:
            pb["comparisons"].append({"model": mname, "comparator": "cf_stability_mlp_unconstrained", "status": "BLOCKED",
                                      "reason": cfinfo["reason"], "needed_file": cfinfo["needed_file"],
                                      "copy_from_hpc": cfinfo["copy_from_hpc"],
                                      "unpaired_stored_reference": {"pooled": refs["cf_pooled"],
                                                                    "per_type_spearman": refs["stored_baseline_per_type_spearman"].get("baseline5_cf_stability_mlp"),
                                                                    "label": "stored, not rerun"}})
    pb["cf_baseline"] = cfinfo
    pb["comparator_validation"] = {"baseline1_2_refit_vs_subhi_stored_baselines_12": bl_check,
                                   "subhi_baseline3_stored": b3chk, "subhi_baseline4_stored": b4chk,
                                   "baseline_fit": fit, "subhi_fit_metadata": sb12["fit"]}
    write_json(OUT / "paired_bootstrap.json", pb)
    print("S5 ok: table rows", len(table), "paired comparisons", len(pb["comparisons"]))

    # ---------------------------------------------------------------- S6 documents
    write_json(OUT / "idm_ar1_check.json", idm_res)
    splits = audit.split_comparison(pairs, datasets)
    protocol = audit.protocol_table(ck["checkpoints"], splits)
    ckpt_hashes = {f"{r['controller_type']}_seed_{r['seed']}": r["file_sha256"] for r in ck["checkpoints"]}
    write_json(OUT / "model_identity_manifest.json",
               {**audit.identity_manifest(ck, protocol, ckpt_hashes), "split_comparison_rows": splits})
    b3sf = int(b3.still_falling.sum())
    b4sf = int(b4.still_falling.sum())
    def _g(prefix, g):
        s = table[(table.model.astype(str).str.startswith(prefix)) & (table.group == g)].spearman
        return float(s.iloc[0]) if len(s) and np.isfinite(s.iloc[0]) else float("nan")

    sid3 = refs["stored_baseline_per_type_spearman"].get("baseline3_idm", {})
    cmp_txt = "; ".join(
        f"{g}: Subhi stored {_g('subhi_baseline3_idm', g):.3f} | canonical replay of Subhi params "
        f"{_g('subhi_idm_params_canonical_replay', g):.3f} | Siddharth stored (Results/learned/pass1.json) "
        f"{sid3[g][0] if sid3.get(g) else 'n/a'}" for g in ("human", "ACC-min", "ACC-max"))
    ctx = {"idm_type_cmp": cmp_txt, "checkpoint_audit": ck, "idm_check": idm_res, "table": table, "s1": s1, "protocol": protocol,
           "subhi_flags": f"{b3sf}/84 pairs for his IDM; {b4sf}/84 pairs with >=1 seed for his AR(1)",
           "canon_flags": f"{int(can_idm.still_falling.sum())}/84 for the canonical IDM replay here"}
    audit.write_inconsistencies(ctx)

    # ---------------------------------------------------------------- markdown tables
    main_rows = table[table.kind.astype(str).str.startswith(("rerun", "refit", "stored per-pair", "supplied"))].copy()
    cols = ["model", "group", "score_status", "n_required", "n_finite", "n_failed", "n_nonfinite", "n_non_positive_gap",
            "n_still_falling", "spearman", "spearman_lo", "spearman_hi", "mae", "mae_lo", "mae_hi"]
    L = ["# Comparison table (test split, events_v4, 84 required pairs)", "",
         "Scores: `evaluate.score_v2` semantics (Spearman of D_hat vs D, MAE; 95% percentile CIs from 1000 event-bootstrap resamples, seed 0, "
         "strata vehicle x setting). A missing or non-finite required prediction makes a score UNAVAILABLE (no complete-case substitution; a labelled "
         "complete-case sensitivity is in the CSV). Subhi monotone rows are canonical numpy replays of his checkpoints (float32, R2 on simulated speed).", ""]
    for g in ("overall", "human", "ACC-min", "ACC-max"):
        L += [f"## {g}", "", md_table(main_rows[main_rows.group == g], cols), ""]
    L += ["## Stored aggregates (NOT rerun, NOT paired)", "",
          md_table(table[table.score_status.astype(str).str.startswith("stored, not rerun")],
                   ["model", "group", "spearman", "spearman_lo", "spearman_hi", "mae", "mae_lo", "mae_hi", "n_units", "n_pairs"]), ""]
    if cf is None:
        L += ["## Unconstrained cf-stability baseline: BLOCKED", "",
              f"Per-pair predictions are not in either archive. Place them at `{cfinfo['needed_file']}` (copy of HPC `{cfinfo['copy_from_hpc']}`; "
              "JSON records with event_id, pair_id, D_hat) and re-run `python -m phantomjam.stage0.run_all`; the paired bootstrap then runs automatically. "
              "The stored pooled values (Spearman 0.879, MAE 0.048, STATE.md) and per-type Spearman above are unpaired references only.", ""]
    L += ["## Paired bootstrap (model - comparator), pooled", "",
          "| model | comparator | status | n | Spearman diff [95% CI] | MAE diff [95% CI] |", "| --- | --- | --- | --- | --- | --- |"]
    for e in pb["comparisons"]:
        if e["status"] == "ok":
            g = e["groups"]["overall"]
            L.append(f"| {e['model']} | {e['comparator']} | ok | {g['n_pairs']} | {g['spearman_diff']:+.3f} [{g['spearman_diff_lo']:+.3f}, {g['spearman_diff_hi']:+.3f}] "
                     f"| {g['mae_diff']:+.4f} [{g['mae_diff_lo']:+.4f}, {g['mae_diff_hi']:+.4f}] |")
        else:
            L.append(f"| {e['model']} | {e['comparator']} | {e['status']} | | {e.get('reason', '')[:60]} | |")
    L += ["", "Per-controller paired results: `paired_bootstrap.json`.", ""]
    (OUT / "comparison_table.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------------------------------------------------------- README + provenance
    write_readme(cmdline)
    write_provenance(cmdline, t0)
    log_handoff("S5-S7", f"run_all completed in {time.time() - t0:.0f}s; see Results/stage0/comparison_table.md")
    print(f"done in {time.time() - t0:.0f}s")


def write_readme(cmdline: str) -> None:
    txt = f"""# Stage 0 / 0B outputs

Reproduce (Windows PowerShell 5.1, from `DL\\work`):

```
$env:PYTHONPATH = "Src"
..\\.venv\\Scripts\\python.exe -m phantomjam.stage0.run_all            # ~ minutes, deterministic
..\\.venv\\Scripts\\python.exe -m phantomjam.stage0.run_all --rebuild-data   # also re-runs load_openacc + events_v4 under the Results guard
..\\.venv\\Scripts\\python.exe -m pytest Tests/test_stage0_*.py -q
```

PyTorch and scipy's compiled linear-algebra extension are blocked on this machine; nothing here imports torch. A numpy scipy shim
(`Src/phantomjam/stage0/scipy_shim.py`) is installed automatically on `import phantomjam.stage0`.

Files: `comparison_table.csv/.md`, `predictions/<model>.csv` (per pair), `paired_bootstrap.json`, `checkpoint_audit.json`,
`model_identity_manifest.json`, `repo_reconciliation.csv/.md`, `inconsistencies.md`, `idm_ar1_check.json`, `s1_data_verification.json`,
`provenance_manifest.json`, `s1_regenerated/` (regenerated copies of committed files that the frozen modules overwrite).

Unconstrained cf baseline: BLOCKED unless `work/Inputs/cf_baseline_predictions.json` exists (copy of HPC
`~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json`, JSON records with event_id, pair_id, D_hat).

Last command: `{cmdline}`
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


def write_provenance(cmdline: str, t0: float) -> None:
    pk = {}
    for n in ("numpy", "pandas", "pyarrow", "scipy", "pytest"):
        try:
            pk[n] = md.version(n)
        except Exception:
            pk[n] = None
    inputs, code, outputs = {}, {}, {}
    ins = [s1_data.PAIRS, s1_data.EVENTS, WORK / "Configs/baselines.toml", WORK / "Configs/events_v4.toml",
           WORK / "Configs/splits/by_run_time_blocks.toml", WORK / "Configs/data.toml",
           WORK / "Results/learned/pass1.json", WORK / "STATE.md"]
    ins += sorted(CKPT_DIR.glob("*.pt")) + sorted(CKPT_DIR.glob("*.csv"))
    ins += [SUB_MODELS / "baseline3_idm" / f for f in ("idm_parameters.json", "baseline3_dhat_amendment3_test.csv")]
    ins += [SUB_MODELS / "baseline4_idm_ar1" / f for f in ("ar1_parameters.json", "baseline4_dhat_amendment3_test.csv")]
    ins += sorted((SUB / "Results/baselines_12").glob("*"))
    ins += [SUB / "Src/phantomjam" / f for f in ("monotone_mlp.py", "train.py", "training_data.py", "idm.py", "idm_replay.py",
                                                 "idm_ar1.py", "idm_ar1_replay.py")]
    ins += sorted((INPUTS).glob("*")) if INPUTS.exists() else []
    for p in ins:
        if p.exists():
            inputs[str(p.relative_to(DL)).replace("\\", "/")] = sha256(p)
    for p in sorted((WORK / "Src/phantomjam/stage0").glob("*.py")) + sorted((WORK / "Tests").glob("test_stage0_*.py")):
        code[str(p.relative_to(WORK)).replace("\\", "/")] = sha256(p)
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "provenance_manifest.json":
            outputs[str(p.relative_to(WORK)).replace("\\", "/")] = sha256(p)
    write_json(OUT / "provenance_manifest.json", {
        "generated_utc": now_iso(), "command_line": cmdline, "python": sys.version, "platform": platform.platform(),
        "packages": pk, "torch_imported": "torch" in sys.modules, "elapsed_seconds": round(time.time() - t0, 1),
        "inputs_sha256": inputs, "code_sha256": code, "outputs_sha256": outputs,
        "pristine_trees_note": "src_sidold and src_main are never written by this code (only read)."})


if __name__ == "__main__":
    main()
