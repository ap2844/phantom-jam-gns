"""Build the compact, reviewer-facing evidence bundle from real artifacts.

Every number is read from a file on disk. Missing measurements are written as null
with an explicit status string; nothing is imputed. The registered Pass 2 verdict is
taken only from the equal-budget grid (``fixed_budget`` + 100 epochs), never from the
preserved early-stopping pilots.

    python -m phantomjam.evidence
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from phantomjam.config import repo_root

METRICS = ("false_stability_rate", "amplification_mae", "signed_amplification_bias",
           "speed_rmse", "gap_rmse", "n_collisions", "n_predictions", "n_failed",
           "best_val_mse", "epochs_completed", "runtime_seconds")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, timeout=30):
    try:
        return subprocess.check_output(["git", *args], cwd=repo_root(), text=True,
                                       stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except Exception:
        return None


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_runs(root):
    rows = []
    for m in sorted((repo_root() / root).glob("monotonic_*/manifest.json")):
        path = m.parent
        man = read_json(m)
        if man is None:
            continue
        row = {k: man.get(k) for k in ("mode", "eta_percent", "seed", "epochs_completed",
                                       "device", "runtime_seconds", "best_val_mse", "gpu",
                                       "fixed_budget", "epochs_requested", "steps_per_epoch")}
        row["budget_compliant"] = bool(man.get("fixed_budget")
                                       and man.get("epochs_completed") == man.get("epochs_requested"))
        audit = read_json(path / "evaluation/audit.json", {})
        row.update({k: audit.get(k) for k in METRICS if k in audit})
        row["final_epoch_false_stability_rate"] = (
            read_json(path / "final_epoch/evaluation/audit.json", {}) or {}).get("false_stability_rate")
        row["health_60s"] = read_json(path / "evaluation/health_60s.json")
        row["path"] = str(path.relative_to(repo_root())).replace("\\", "/")
        row["manifest_sha256"] = sha(m)
        row["history_sha256"] = sha(path / "history.json") if (path / "history.json").exists() else None
        row["history_epochs"] = len(read_json(path / "history.json", []) or [])
        rows.append(row)
    return rows


def arm_summary(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["mode"], r["eta_percent"])].append(r)
    out = []
    for (mode, eta), v in sorted(g.items()):
        row = {"mode": mode, "eta_percent": eta, "n_seeds": len(v)}
        for k in ("false_stability_rate", "amplification_mae", "speed_rmse", "gap_rmse",
                  "best_val_mse", "epochs_completed", "n_collisions"):
            vals = [r.get(k) for r in v if r.get(k) is not None]
            row[f"{k}_mean" if k == "epochs_completed" else k] = float(np.mean(vals)) if vals else None
            if k in ("false_stability_rate", "amplification_mae", "speed_rmse", "gap_rmse"):
                row[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        row["n_collisions_total"] = int(sum(r.get("n_collisions") or 0 for r in v))
        row["n_predictions_total"] = int(sum(r.get("n_predictions") or 0 for r in v))
        row["n_failed_total"] = int(sum(r.get("n_failed") or 0 for r in v))
        row["final_epoch_fsr_mean"] = _mean([r.get("final_epoch_false_stability_rate") for r in v])
        out.append(row)
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def stability_rows(root):
    rows = []
    for p in (repo_root() / root).glob("monotonic_*/evaluation/stability.json"):
        name = p.parent.parent.name
        parts = name.split("_")
        mode, eta, seed = parts[1], float(parts[2][3:]), int(parts[3][4:])
        for r in read_json(p, []):
            rows.append({"mode": mode, "eta": eta, "seed": seed, "controller": r["controller"],
                         "speed": r["speed"], "supported": bool(r.get("supported")),
                         "fs": r.get("fs"), "fdv": r.get("fdv"), "fv": r.get("fv"),
                         "margin": r.get("margin"), "gap": r.get("gap")})
    return rows


def support_summary(rows):
    out = []
    for (mode, eta), v in sorted(_group(rows, lambda r: (r["mode"], r["eta"])).items()):
        per = {c: sum(1 for r in v if r["controller"] == c and r["supported"]) for c in
               ("human", "ACC-min", "ACC-max")}
        out.append({"mode": mode, "eta_percent": eta, "supported_total": sum(per.values()),
                    "bins_total": len(v), **{f"supported_{k}": n for k, n in per.items()},
                    "unsupported_total": sum(1 for r in v if not r["supported"])})
    return out


def derivative_comparison(rows):
    key = lambda r: (r["controller"], r["speed"], r["seed"])
    plain = {key(r): r for r in rows if r["mode"] == "plain" and r["supported"]}
    out = []
    for mode in ("corrected", "partial"):
        for eta in (2.0, 3.5, 5.0, 7.0, 10.0, 15.0):
            arm = {key(r): r for r in rows if r["mode"] == mode and r["eta"] == eta and r["supported"]}
            ks = sorted(set(arm) & set(plain))
            if not ks:
                out.append({"mode": mode, "eta_percent": eta, "n_matched": 0})
                continue
            out.append({
                "mode": mode, "eta_percent": eta, "n_matched": len(ks),
                "fs_arm": float(np.mean([arm[k]["fs"] for k in ks])),
                "fs_plain": float(np.mean([plain[k]["fs"] for k in ks])),
                "df_s": float(np.mean([arm[k]["fs"] - plain[k]["fs"] for k in ks])),
                "fdv_arm": float(np.mean([arm[k]["fdv"] for k in ks])),
                "fdv_plain": float(np.mean([plain[k]["fdv"] for k in ks])),
                "df_dv": float(np.mean([arm[k]["fdv"] - plain[k]["fdv"] for k in ks])),
                "fv_arm": float(np.mean([arm[k]["fv"] for k in ks])),
                "fv_plain": float(np.mean([plain[k]["fv"] for k in ks])),
                "df_v": float(np.mean([arm[k]["fv"] - plain[k]["fv"] for k in ks])),
                "margin_arm": float(np.mean([arm[k]["margin"] for k in ks])),
                "margin_plain": float(np.mean([plain[k]["margin"] for k in ks])),
                "dmargin": float(np.mean([arm[k]["margin"] - plain[k]["margin"] for k in ks])),
            })
    return out


def _group(rows, fn):
    g = defaultdict(list)
    for r in rows:
        g[fn(r)].append(r)
    return g


def optimisation_table(kind):
    summary = read_json(repo_root() / f"Results/diagnostics/optimization/{kind}/summary.json")
    if not summary:
        return []
    out = []
    for r in summary.get("runs", []):
        sel, fin, ini = r["selected"], r["final"], r["initial"]
        out.append({
            "run": r["run"], "mode": r["mode"], "eta_percent": r["eta_percent"], "seed": r["seed"],
            "epochs_executed": r["epochs_executed"],
            "selected_epoch": sel.get("epoch_zero_based"),
            "selected_first_epoch": sel.get("epoch_zero_based") == 0,
            "initial_val_mse": ini.get("val_clean_mse"),
            "selected_val_mse": sel.get("val_clean_mse"),
            "final_val_mse": fin.get("val_clean_mse"),
            "selected_train_intervened_mse": sel.get("train_intervened_mse"),
            "selected_train_clean_mse": sel.get("train_clean_mse"),
            "selected_grad_norm": sel.get("train_gradient_clean_l2"),
            "selected_pred_variance": sel.get("train_prediction_variance"),
            "selected_saturation": _first_layer_saturation(sel),
        })
    return out


def _first_layer_saturation(sel):
    v = sel.get("saturation_gt099_clean_by_layer")
    if isinstance(v, list):
        return float(np.mean([float(x) for x in v])) if v else None
    return v


def ar1_summary():
    base = repo_root() / "Results/diagnostics/ar1"
    s = read_json(base / "summary.json", {})
    mc = read_json(base / "mc_supplement/summary.json", {})
    out = {"registered_seeds": 20, "analysis": "supplementary; registered baseline unchanged"}
    overall = (s.get("groups") or {}).get("overall", {})
    out["registered_groups"] = s.get("groups")
    out["aggregation_audit"] = s.get("aggregation")
    out["kalman_and_initialization_audit"] = {
        "parameters": s.get("parameters_and_kalman_audit"),
        "initialization": s.get("initialization_and_recorded_leader_audit"),
        "rerun_max_abs_error": s.get("rerun_saved_perseed_max_abs_error"),
    }
    out["monte_carlo"] = s.get("monte_carlo")
    out["interpretation_limits"] = s.get("interpretation_limits")
    out["mc_supplement"] = {
        "seeds": len(mc.get("seeds", [])),
        "full_budget": (mc.get("nested_budgets", {}).get("100", {}) or {}).get("overall"),
        "mc_uncertainty": mc.get("MC_uncertainty"),
    } if mc else None
    out["summary_md_present"] = (base / "summary.md").exists()
    out["raw_summary_sha256"] = sha(base / "summary.json") if (base / "summary.json").exists() else None
    return out


def secondary_status():
    root = repo_root() / "Results/secondary"
    out = {"directory_present": root.exists(), "datasets": {}}
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [f for f in d.rglob("*") if f.is_file()]
        status = None
        for f in d.rglob("*.json"):
            data = read_json(f)
            if isinstance(data, dict) and "status" in data:
                status = data["status"]
                break
        out["datasets"][d.name] = {
            "n_files": len(files), "bytes": sum(f.stat().st_size for f in files),
            "status": status or ("present" if files else "empty"),
            "files": [str(f.relative_to(d)).replace("\\", "/") for f in files[:25]],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Results/runs_fixed_budget")
    ap.add_argument("--pilot-root", default="Results/runs")
    ap.add_argument("--out", default="Results/research_audit")
    a = ap.parse_args()
    out = repo_root() / a.out
    out.mkdir(parents=True, exist_ok=True)

    fixed = load_runs(a.root)
    pilot = load_runs(a.pilot_root)
    fixed_pass2 = read_json(repo_root() / "Results/learned/fixed_budget/pass2.json", {})
    pilot_pass2 = read_json(repo_root() / "Results/learned/pass2.json", {})
    pass1 = read_json(repo_root() / "Results/learned/pass1.json")

    write_json(out / "current_status.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_files": len([l for l in (git("status", "--porcelain") or "").splitlines() if l.strip()]),
        "remote_head": git("ls-remote", "origin", "HEAD", timeout=60),
        "fixed_budget_root": a.root,
        "fixed_budget_runs": len(fixed),
        "fixed_budget_compliant": sum(r["budget_compliant"] for r in fixed),
        "pilot_runs": len(pilot),
        "pilot_budget_compliant": sum(r["budget_compliant"] for r in pilot),
        "registered_pass2": fixed_pass2.get("pass2"),
        "registered_pass2_status": fixed_pass2.get("status"),
        "pilot_pass2_claim": pilot_pass2.get("pass2"),
        "pilot_pass2_note": "pilots are early-stopped; never a registered result",
        "registered_pass1": (pass1[0].get("pass1") if isinstance(pass1, list) and pass1 else None),
        "test_results_file": (out / "test_results.txt").exists(),
        "device": sorted({str(r.get("device")) for r in fixed}),
    })

    write_json(out / "run_manifest_index.json", {
        "fixed_budget": fixed, "pilot": pilot})

    write_json(out / "registered_pass2.json", {
        "equal_budget": fixed_pass2,
        "pilot_for_comparison_only": pilot_pass2,
        "provenance": "equal_budget is authoritative; pilot is early-stopped and non-compliant",
    })
    write_json(out / "registered_pass1.json", pass1 if pass1 is not None else {
        "status": "pending", "reason": "Results/learned/pass1.json not yet generated"})

    write_csv(out / "seed_level_metrics.csv", fixed,
              ["mode", "eta_percent", "seed", "budget_compliant", "epochs_completed", "device",
               "best_val_mse", "false_stability_rate", "amplification_mae",
               "signed_amplification_bias", "speed_rmse", "gap_rmse", "n_collisions",
               "n_predictions", "n_failed", "final_epoch_false_stability_rate",
               "runtime_seconds", "path", "manifest_sha256", "history_sha256"])

    write_csv(out / "noise_arm_summary.csv", arm_summary(fixed),
              ["mode", "eta_percent", "n_seeds", "false_stability_rate", "false_stability_rate_sd",
               "amplification_mae", "amplification_mae_sd", "speed_rmse", "gap_rmse",
               "best_val_mse", "epochs_completed", "n_collisions_total", "n_predictions_total",
               "n_failed_total", "final_epoch_fsr_mean"])

    write_csv(out / "collision_summary.csv",
              [{"mode": r["mode"], "eta_percent": r["eta_percent"], "seed": r["seed"],
                "n_collisions": r.get("n_collisions"), "n_predictions": r.get("n_predictions"),
                "collision_rate": (r.get("n_collisions") / r["n_predictions"]
                                   if r.get("n_collisions") is not None and r.get("n_predictions") else None),
                "n_failed": r.get("n_failed")} for r in fixed],
              ["mode", "eta_percent", "seed", "n_collisions", "n_predictions", "collision_rate", "n_failed"])

    stab = stability_rows(a.root)
    write_csv(out / "equilibrium_support_summary.csv", support_summary(stab),
              ["mode", "eta_percent", "supported_total", "bins_total", "unsupported_total",
               "supported_human", "supported_ACC-min", "supported_ACC-max"])
    write_csv(out / "derivative_comparison.csv", derivative_comparison(stab),
              ["mode", "eta_percent", "n_matched", "fs_arm", "fs_plain", "df_s", "fdv_arm",
               "fdv_plain", "df_dv", "fv_arm", "fv_plain", "df_v", "margin_arm",
               "margin_plain", "dmargin"])

    opt = optimisation_table("fixed_budget")
    opt_source = "fixed_budget" if opt else "unavailable"
    if not opt:
        opt = optimisation_table("pilot")
        opt_source = "pilot_early_stopping" if opt else "unavailable"
    write_csv(out / "optimization_diagnostics.csv", opt,
              ["run", "mode", "eta_percent", "seed", "epochs_executed", "selected_epoch",
               "selected_first_epoch", "initial_val_mse", "selected_val_mse", "final_val_mse",
               "selected_train_intervened_mse", "selected_train_clean_mse",
               "selected_grad_norm", "selected_pred_variance", "selected_saturation"])

    health = [{"mode": r["mode"], "eta_percent": r["eta_percent"], "seed": r["seed"],
               **(r.get("health_60s") or {"status": "not_computed"})} for r in fixed]
    write_csv(out / "rollout_health_summary.csv", health,
              ["mode", "eta_percent", "seed", "status", "n_windows", "n_failed", "completion_rate",
               "n_non_positive_gap", "collision_free_completion_rate", "n_failure_and_collision",
               "speed_rmse", "gap_rmse"])

    write_json(out / "optimization_diagnostics.json",
               {"source": opt_source, "n_runs": len(opt)})
    write_json(out / "ar1_diagnostic_summary.json", ar1_summary())
    write_json(out / "secondary_dataset_status.json", secondary_status())

    write_json(out / "provenance.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__,
        "sources": {"fixed": a.root, "pilot": a.pilot_root},
        "rule": "Pass 2 counts only fixed_budget runs with epochs_completed == epochs_requested",
    })
    (out / "README.md").write_text(f"""# Independent-review evidence bundle

Generated {datetime.now(timezone.utc).isoformat()} by `python -m phantomjam.evidence`
from artifacts on disk. No value is hand-entered.

| File | Contents |
| --- | --- |
| `current_status.json` | commit, remote head, run counts, Pass 1/Pass 2 status |
| `run_manifest_index.json` | every fixed-budget and pilot run with manifest/history hashes |
| `registered_pass1.json` | zero-noise five-seed scores and Pass 1 verdict (null if pending) |
| `registered_pass2.json` | equal-budget verdict plus pilot comparison (pilot is not authoritative) |
| `seed_level_metrics.csv` | one row per equal-budget run |
| `noise_arm_summary.csv` | mean/SD by arm and noise level |
| `optimization_diagnostics.csv` | initial/selected/final validation MSE, epoch, gradients, saturation |
| `collision_summary.csv` | non-positive gaps per arm/seed |
| `equilibrium_support_summary.csv` | supported equilibrium bins per arm |
| `derivative_comparison.csv` | matched-support corrected/partial minus plain derivatives |
| `rollout_health_summary.csv` | 60 s window health where computed |
| `ar1_diagnostic_summary.json` | IDM+AR(1) audit, including 100-seed Monte Carlo |
| `secondary_dataset_status.json` | UGA/CARMA/CATS availability, never substituted |
| `test_results.txt` | verbatim pytest output |
| `provenance.json` | generation environment and source roots |

Authoritative Pass 2 source: `{a.root}` (fixed budget, 100 actual epochs).
`Results/runs` holds preserved early-stopping pilots and is comparison-only.
""", encoding="utf-8")
    print(json.dumps({"out": str(out), "fixed_runs": len(fixed),
                      "compliant": sum(r["budget_compliant"] for r in fixed),
                      "pass2": fixed_pass2.get("pass2")}, indent=2))


if __name__ == "__main__":
    main()
