"""Equal-budget (100 actual epoch) noise-audit grid on any available device.

The registered repair in Docs/implementation_audit.md and Docs/model_spec.md requires
every arm to execute 100 actual epochs with patience disabled, matched sampled rows and
matched noise draws. The preserved HPC artifacts are early-stopped pilots, so they
cannot answer Pass 2. This module runs the repaired grid into a *separate* output root
so those pilot artifacts are never overwritten, then aggregates Pass 2 only from
manifests that actually record ``fixed_budget`` and ``epochs_completed == 100``.

The model is a width-64 monotonic MLP (298,348 training rows, 300 steps/epoch); a CPU
run is roughly 0.9 s/epoch, so the whole 95-model grid is practical without a GPU.
Device and library versions are recorded in every manifest.

Usage
-----
    python -m phantomjam.fixed_budget --all --workers 6
    python -m phantomjam.fixed_budget --mode corrected --eta 3.5 --seed 0
    python -m phantomjam.fixed_budget --aggregate
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from phantomjam.config import repo_root, load_config
from phantomjam.experiment import evaluate_run, rollout_health
from phantomjam.learn_data import load_learning_data
from phantomjam.training import load_model, train

DEFAULT_ROOT = "Results/runs_fixed_budget"
ARMS = ("plain", "corrected", "partial")


def run_name(mode, eta, seed):
    return f"monotonic_{mode}_eta{eta:g}_seed{seed}"


def complete(path, epochs):
    manifest = path / "manifest.json"
    if not manifest.exists():
        return False
    m = json.loads(manifest.read_text())
    return bool(
        m.get("fixed_budget")
        and m.get("epochs_completed") == epochs
        and (path / "evaluation/audit.json").exists()
        and (path / "final_epoch/evaluation/audit.json").exists()
    )


def run_one(mode, eta, seed, root, device, epochs=None, data=None, force=False):
    cfg = load_config("Configs/training.toml")
    epochs = epochs or cfg["epochs"]
    path = repo_root() / root / run_name(mode, eta, seed)
    if not force and complete(path, epochs):
        return {"run": path.name, "status": "already_complete"}
    data = data or load_learning_data()
    tick = time.perf_counter()
    model, path = train(
        mode, eta, seed, data=data, epochs=epochs, fixed_budget=True,
        out_root=repo_root() / root, device=device,
    )
    result = evaluate_run(model, data, path, full=(mode == "zero"))
    final_model, _ = load_model(path / "last.pt", device="cpu")
    evaluate_run(final_model, data, path / "final_epoch", full=False)
    if mode == "zero":
        (path / "evaluation/health_60s.json").write_text(
            json.dumps(rollout_health(model, data), indent=2))
    return {"run": path.name, "status": "trained",
            "seconds_total": round(time.perf_counter() - tick, 2), **result}


def grid(seeds=(0, 1, 2, 3, 4)):
    cfg = load_config("Configs/training.toml")
    jobs = [("zero", 0.0, s) for s in seeds]
    jobs += [(mode, eta, s) for eta in cfg["noise_percent"] if eta
             for mode in ARMS for s in seeds]
    return jobs


def aggregate(root=DEFAULT_ROOT):
    cfg = load_config("Configs/training.toml")
    epochs = cfg["epochs"]
    out_dir = repo_root() / "Results/learned/fixed_budget"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, rejected = [], []
    for manifest in sorted((repo_root() / root).glob("monotonic_*/manifest.json")):
        path = manifest.parent
        m = json.loads(manifest.read_text())
        audit = path / "evaluation/audit.json"
        final = path / "final_epoch/evaluation/audit.json"
        row = {k: m.get(k) for k in ("mode", "eta_percent", "seed", "runtime_seconds",
                                     "best_val_mse", "epochs_completed", "device")}
        row["budget_compliant"] = bool(m.get("fixed_budget") and m.get("epochs_completed") == epochs)
        if audit.exists():
            row.update(json.loads(audit.read_text()))
        row["final_epoch_sensitivity"] = json.loads(final.read_text()) if final.exists() else None
        health = path / "evaluation/health_60s.json"
        row["health_60s"] = json.loads(health.read_text()) if health.exists() else None
        row["path"] = str(path.relative_to(repo_root())).replace("\\", "/")
        (rows if row["budget_compliant"] and audit.exists() else rejected).append(row)

    conditions, by_eta, final_by_eta = [], {}, {}
    for seed in range(5):
        rs = [r for r in rows if r["seed"] == seed]
        corrected = [r for r in rs if r["mode"] == "corrected" and r["eta_percent"] in (3.5, 5, 7)]
        plain = [r for r in rs if r["mode"] == "plain" and r["eta_percent"] == 10]
        ok = None
        if len(corrected) == 3 and len(plain) == 1 and all(
                r.get("false_stability_rate") is not None for r in corrected + plain):
            ok = (any(r["false_stability_rate"] > .5 for r in corrected)
                  and plain[0]["false_stability_rate"] < .2)
        conditions.append({"seed": seed, "complete": len(corrected) == 3 and len(plain) == 1,
                           "both_conditions": ok})

    for eta in (3.5, 5.0, 7.0):
        hits, final_hits = [], []
        for seed in range(5):
            cor = [r for r in rows if r["seed"] == seed and r["mode"] == "corrected"
                   and r["eta_percent"] == eta]
            pla = [r for r in rows if r["seed"] == seed and r["mode"] == "plain"
                   and r["eta_percent"] == 10]
            if cor and pla:
                c, p = cor[0], pla[0]
                if c.get("false_stability_rate") is not None and p.get("false_stability_rate") is not None \
                        and c["false_stability_rate"] > .5 and p["false_stability_rate"] < .2:
                    hits.append(seed)
                fc = (c.get("final_epoch_sensitivity") or {}).get("false_stability_rate")
                fp = (p.get("final_epoch_sensitivity") or {}).get("false_stability_rate")
                if fc is not None and fp is not None and fc > .5 and fp < .2:
                    final_hits.append(seed)
        by_eta[str(eta)] = {"successful_seeds": hits, "n": len(hits)}
        final_by_eta[str(eta)] = {"successful_seeds": final_hits, "n": len(final_hits)}

    expected = len(grid())
    all_compliant = bool(rows) and len(rows) == expected and all(r["budget_compliant"] for r in rows) \
        and all(r.get("false_stability_rate") is not None or r["n_failed"] for r in rows)
    result = {
        "analysis": "amended analysis (3), equal-budget repair",
        "registered_runs_expected": expected,
        "runs_completed": len(rows),
        "runs_rejected_noncompliant": len(rejected),
        "conditions_by_seed": conditions,
        "success_by_common_eta": by_eta,
        "pass2": (max(d["n"] for d in by_eta.values()) >= 3) if all_compliant else None,
        "status": "complete" if all_compliant else "incomplete; only compliant 100-epoch runs count",
        "n_equal_budget_completed": sum(r["budget_compliant"] for r in rows),
        "partial_alpha": .5,
        "partial_status": "exploratory preselected alpha, not test-tuned",
        "device": sorted({str(r.get("device")) for r in rows}),
        "final_epoch_sensitivity": {
            "role": "supplementary fixed-final checkpoint; never replaces primary validation selection",
            "success_by_common_eta": final_by_eta,
            "pass2": (max(d["n"] for d in final_by_eta.values()) >= 3) if all_compliant else None,
        },
    }
    (out_dir / "runs.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "pass2.json").write_text(json.dumps(result, indent=2))
    if rejected:
        (out_dir / "rejected_noncompliant.json").write_text(json.dumps(rejected, indent=2))
    return result


def health_all(root=DEFAULT_ROOT, redo=False):
    """Write the 60 s rollout-health audit for every fixed-budget run that lacks one."""
    torch.set_num_threads(1)
    data = load_learning_data()
    written, skipped = [], []
    for manifest in sorted((repo_root() / root).glob("monotonic_*/manifest.json")):
        path = manifest.parent
        target = path / "evaluation/health_60s.json"
        if target.exists() and not redo:
            skipped.append(path.name)
            continue
        model, _ = load_model(path / "best.pt", device="cpu")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rollout_health(model, data), indent=2))
        written.append(path.name)
        print(json.dumps({"health": path.name, "n_windows": json.loads(target.read_text())["n_windows"]}),
              flush=True)
    return {"written": len(written), "skipped": len(skipped)}


def spawn_all(root, workers, device):
    root_path = repo_root() / root
    logs = repo_root() / "Results/learned/fixed_budget_logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root() / "Src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("SLURM_CPUS_PER_TASK", "1")
    pending = [j for j in grid() if not complete(root_path / run_name(*j), 100)]
    print(f"pending {len(pending)} of {len(grid())}", flush=True)
    running = {}
    failures = []
    while pending or running:
        while pending and len(running) < workers:
            mode, eta, seed = pending.pop(0)
            name = run_name(mode, eta, seed)
            log = open(logs / f"{name}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-u", "-m", "phantomjam.fixed_budget",
                   "--mode", mode, "--eta", str(eta), "--seed", str(seed),
                   "--root", root, "--device", device]
            p = subprocess.Popen(cmd, cwd=repo_root(), env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
            running[name] = (p, log, time.time())
            print(f"start {name}", flush=True)
        time.sleep(3)
        for name, (p, log, started) in list(running.items()):
            if p.poll() is not None:
                log.close()
                elapsed = time.time() - started
                print(f"done  {name} exit={p.returncode} {elapsed:.0f}s", flush=True)
                if p.returncode:
                    failures.append(name)
                del running[name]
    print(f"failures={failures}", flush=True)
    return aggregate(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode")
    ap.add_argument("--eta", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        print(json.dumps(aggregate(a.root), indent=2))
    elif a.health:
        print(json.dumps(health_all(a.root, a.redo), indent=2))
    elif a.all:
        print(json.dumps(spawn_all(a.root, a.workers, a.device), indent=2))
    else:
        if a.mode is None or a.seed is None:
            ap.error("--mode and --seed are required without --all/--aggregate")
        print(json.dumps(run_one(a.mode, a.eta or 0.0, a.seed, a.root, a.device), indent=2))


if __name__ == "__main__":
    main()
