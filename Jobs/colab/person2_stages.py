"""Compute stages of the Person 2 Colab job. Jobs/colab/person2_job.py runs each stage here in a fresh
Python interpreter (so the pinned numpy/pandas/scipy installed in S0 are the ones imported).

    python Jobs/colab/person2_stages.py <stage> --out-root DIR --gates DIR --tmp DIR [--smoke]
                                         [--run-id ID --run-dir DIR]
Stages:
  s1      raw-file check and pair-table rebuild check
  s2      events v1 to v4 rebuilt with the repo's modules; v4 must equal the frozen table, v1 to v3
          summaries and counts must match the committed ones; Results/events*/ restored afterwards
  s3      gates: full pytest suite, B3 replay (exact), 15 monotone checkpoints (< 1e-6)
  s5      D_hat and Pass 1 for v4 (primary) and v1 to v3 (reported alongside); within-type (exploratory)
  s6      closed-loop error (EXPLORATORY)
  s7      R4 and R5 (EXPLORATORY)
  report  Docs/colab_run_<run-id>.md and the progress-tracker subsection
Outputs go under --out-root at repo-relative paths (Results/..., Docs/...); gate results to --gates.
Exit code 1 with a GATE FAILED message when a gate fails.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import tomllib
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TYPES = ["human", "ACC-min", "ACC-max"]
NEW_TEST_FILES = ["Tests/test_version_replay.py", "Tests/test_closed_loop.py",
                  "Tests/test_exploratory_r45.py"]
EXPECTED_BASE_TESTS = 104
RAW_FILES, RAW_BYTES, PAIR_ROWS = 13, 100_488_029, 539_147
ALONGSIDE = "reported alongside; v4 is the primary test"
SUMMARY_MD = {"v1": "Results/events/astazero/summary.md", "v2": "Results/events_v2/astazero/summary.md",
              "v3": "Results/events_v3/astazero/summary.md", "v4": "Results/events_v4/astazero/summary.md"}
EVENT_FILES = {"v1": "events.parquet", "v2": "events_v2.parquet", "v3": "events_v3.parquet",
               "v4": "events_v4.parquet"}
# HANDOFF.md, "Pickup check" item 3 (labels at 1.05 over pairs with D; test classes over scored test
# pairs with D).
EXPECTED_COUNTS = {
    "v1": {"events": 33, "pairs": 132, "grows": 123, "dies": 2, "dead_band": 7, "test_events": 11,
           "test_pairs": 44},
    "v2": {"events": 59, "pairs": 236, "grows": 165, "dies": 23, "dead_band": 48, "test_events": 21,
           "test_pairs": 84},
    "v3": {"events": 59, "pairs": 236, "with_D": 234, "grows": 165, "dies": 25, "dead_band": 44,
           "test_grows": 61, "test_dies": 11, "test_dead_band": 12},
    "v4": {"events": 59, "pairs": 236, "with_D": 234, "grows": 171, "dies": 14, "dead_band": 49,
           "test_grows": 63, "test_dies": 7, "test_dead_band": 14},
}
B5_REL = "Results/models/baseline5_registered"
MAIN_DIR = ROOT / "Results/models/baseline5_cf_stability_mlp"

# predictor keys -> table names
NAMES = {
    "B1": "B1 type only",
    "B2": "B2 short gap",
    "B3": "B3 IDM",
    "B4": "B4 IDM + AR(1) (mean of D over noise seeds 0-19)",
    "B5reg": "B5 registered (unconstrained cf-stability MLP, seed 0)",
    "main_mean": "main model early (mean of 5 per-seed D_hat; primary, D3)",
    **{f"main_s{s}": f"main model early, seed {s}" for s in range(5)},
}
BASELINES = ["B1", "B2", "B3", "B4", "B5reg"]
MAIN_SEEDS = [f"main_s{s}" for s in range(5)]
ORDER = BASELINES + ["main_mean"] + MAIN_SEEDS


class GateFailure(Exception):
    pass


def jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json_default))


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def eval_kw() -> dict:
    c = tomllib.loads((ROOT / "Configs/eval.toml").read_text())
    return {"n_boot": int(c["n_boot"]), "ci": float(c["ci"]), "seed": int(c["seed"]),
            "strata": tuple(c["strata"])}


def git(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True, text=True)


def frames_compare(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-9) -> dict:
    """Frame equality: bit-identical, else equal within atol on float columns (all other columns exact)."""
    res = {"rows": [int(len(a)), int(len(b))], "columns_equal": list(a.columns) == list(b.columns)}
    if not res["columns_equal"] or len(a) != len(b):
        res.update(equal=False, exact=False, max_abs_diff=None,
                   detail=f"columns or rows differ: {sorted(set(a.columns) ^ set(b.columns))}")
        return res
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        res.update(equal=True, exact=True, max_abs_diff=0.0, detail="bit-identical")
        return res
    except AssertionError as e:
        first = str(e)[:400]
    md = 0.0
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for c in a.columns:
            if pd.api.types.is_float_dtype(a[c]) and pd.api.types.is_float_dtype(b[c]):
                d = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
                if np.isfinite(d).any():
                    md = max(md, float(np.nanmax(d)))
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0.0, atol=atol)
        res.update(equal=True, exact=False, max_abs_diff=md,
                   detail=f"equal within atol {atol}, not bit-identical ({first})")
    except AssertionError as e:
        res.update(equal=False, exact=False, max_abs_diff=md, detail=str(e)[:1500])
    return res


def maxdiff(a, b) -> float:
    """Max |a - b|; NaN in both counts as equal, NaN in one as infinite."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isnan(a) & np.isnan(b)
    one = np.isnan(a) ^ np.isnan(b)
    if one.any():
        return float("inf")
    d = np.abs(a[~both] - b[~both])
    return float(d.max()) if d.size else 0.0


# ================================================================ S1
def s1(a) -> None:
    raw = ROOT / "Data/raw/astazero"
    files = sorted(p for p in raw.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    g = {"raw_files": len(files), "raw_bytes": total,
         "raw_expected": [RAW_FILES, RAW_BYTES],
         "raw_ok": len(files) == RAW_FILES and total == RAW_BYTES,
         "raw_list": [[str(p.relative_to(raw)), p.stat().st_size] for p in files]}
    print(f"raw/astazero: {len(files)} files, {total:,} bytes (expected {RAW_FILES}, {RAW_BYTES:,})")
    ref = ROOT / "Data/processed/astazero/pairs.parquet"
    if not ref.exists():
        jdump(Path(a.gates) / "s1.json", {**g, "ok": False, "error": "no reference pairs.parquet"})
        raise GateFailure("Data/processed/astazero/pairs.parquet is not in <drive-root>/Data; it is the "
                          "reference the rebuild must equal")
    tmp = Path(a.tmp) / "pairs_rebuild"
    tmp.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "Configs/data.toml").read_text()
    text = re.sub(r'(?m)^pairs\s*=.*$', f'pairs = "{(tmp / "pairs.parquet").as_posix()}"', text)
    text = re.sub(r'(?m)^drop_report\s*=.*$', f'drop_report = "{(tmp / "drop_report.json").as_posix()}"',
                  text)
    cfgp = tmp / "data_rebuild.toml"          # a temporary copy; Configs/ is never written
    cfgp.write_text(text)
    from phantomjam import load_openacc
    t0 = time.time()
    load_openacc.main(["--config", str(cfgp)])
    rebuilt = pd.read_parquet(tmp / "pairs.parquet")
    refdf = pd.read_parquet(ref)
    cmp = frames_compare(rebuilt, refdf)
    g.update({"rebuild_s": time.time() - t0, "pairs_rows_rebuilt": int(len(rebuilt)),
              "pairs_rows_reference": int(len(refdf)), "pairs_rows_expected": PAIR_ROWS,
              "pairs_compare": cmp,
              "drop_report_identical_to_committed_info_only":
                  (tmp / "drop_report.json").read_bytes() == (ROOT / "Results/stats/drop_report.json").read_bytes()})
    g["ok"] = bool(g["raw_ok"] and cmp["equal"] and len(rebuilt) == PAIR_ROWS == len(refdf))
    jdump(Path(a.gates) / "s1.json", g)
    print(json.dumps({k: g[k] for k in ("raw_ok", "pairs_rows_rebuilt", "ok")}), cmp["detail"])
    if not g["ok"]:
        raise GateFailure(f"S1 data check failed: raw_ok={g['raw_ok']}, rows={len(rebuilt)}, "
                          f"compare={cmp['detail']}")


# ================================================================ S2
def _cls(s: pd.Series) -> pd.Series:
    return s.map({1.0: "grows", 0.0: "dies"}).fillna("dead_band")


def version_counts(ev: pd.DataFrame) -> dict:
    d = ev[ev["D"].notna()]
    c = _cls(d["label_105"]).value_counts()
    test = ev[ev["split"] == "test"]
    ts = test[test["scored"].astype(bool) & test["D"].notna()]
    tc = _cls(ts["label_105"]).value_counts()
    return {"events": int(ev["event_id"].nunique()), "pairs": int(len(ev)), "with_D": int(len(d)),
            "grows": int(c.get("grows", 0)), "dies": int(c.get("dies", 0)),
            "dead_band": int(c.get("dead_band", 0)), "test_events": int(test["event_id"].nunique()),
            "test_pairs": int(len(test)), "test_scored_with_D": int(len(ts)),
            "test_grows": int(tc.get("grows", 0)), "test_dies": int(tc.get("dies", 0)),
            "test_dead_band": int(tc.get("dead_band", 0))}


def s2(a) -> None:
    proc = ROOT / "Data/processed/astazero"
    frozen = proc / "events_v4.parquet"
    if not frozen.exists():
        jdump(Path(a.gates) / "s2.json", {"ok": False, "error": "no frozen events_v4.parquet"})
        raise GateFailure("Data/processed/astazero/events_v4.parquet (the frozen v4 table) is not in "
                          "<drive-root>/Data")
    keep = Path(a.tmp) / "frozen"
    keep.mkdir(parents=True, exist_ok=True)
    for f in EVENT_FILES.values():
        if (proc / f).exists():
            shutil.copy2(proc / f, keep / f)
    timings = {}
    for mod in ("events", "events_v2", "events_v3", "events_v4"):
        t0 = time.time()
        print(f"$ python -m phantomjam.{mod} --campaign astazero", flush=True)
        subprocess.run([sys.executable, "-m", f"phantomjam.{mod}", "--campaign", "astazero"], cwd=ROOT,
                       check=True)
        timings[mod] = time.time() - t0
    g = {"timings_s": timings}
    g["v4_vs_frozen"] = frames_compare(pd.read_parquet(proc / "events_v4.parquet"),
                                       pd.read_parquet(keep / "events_v4.parquet"))
    g["previous_tables_on_drive_info_only"] = {}
    for v in ("v1", "v2", "v3"):
        if (keep / EVENT_FILES[v]).exists():
            g["previous_tables_on_drive_info_only"][v] = frames_compare(
                pd.read_parquet(proc / EVENT_FILES[v]), pd.read_parquet(keep / EVENT_FILES[v]))["detail"]
    g["summary_md_identical"] = {}
    for v, path in SUMMARY_MD.items():
        diff = git("diff", "--stat", "--", path, check=False).stdout.strip()
        g["summary_md_identical"][v] = diff == ""
        if diff:
            g.setdefault("summary_md_diff", {})[v] = git("diff", "--", path, check=False).stdout[:3000]
    g["counts"], g["counts_ok"] = {}, {}
    for v, f in EVENT_FILES.items():
        c = version_counts(pd.read_parquet(proc / f))
        g["counts"][v] = c
        g["counts_ok"][v] = all(c[k] == x for k, x in EXPECTED_COUNTS[v].items())
    g["expected_counts"] = EXPECTED_COUNTS
    # restore every frozen result file the rebuild rewrote (summaries, overviews, data_quality.json)
    dirs = ["Results/events", "Results/events_v2", "Results/events_v3", "Results/events_v4"]
    g["files_rewritten_before_restore"] = git("status", "--porcelain", "--", *dirs).stdout.splitlines()
    git("checkout", "--", *dirs)
    git("clean", "-fdq", "--", *dirs)
    g["status_after_restore"] = git("status", "--porcelain", "--", *dirs).stdout.splitlines()
    g["ok"] = bool(g["v4_vs_frozen"]["equal"]
                   and all(g["summary_md_identical"][v] for v in ("v1", "v2", "v3"))
                   and all(g["counts_ok"].values()) and not g["status_after_restore"])
    jdump(Path(a.gates) / "s2.json", g)
    print(json.dumps({"v4": g["v4_vs_frozen"]["detail"], "md": g["summary_md_identical"],
                      "counts_ok": g["counts_ok"], "ok": g["ok"]}))
    if not g["ok"]:
        raise GateFailure("S2 events check failed: " + json.dumps(
            {"v4": g["v4_vs_frozen"]["detail"][:300], "summary_md_identical": g["summary_md_identical"],
             "counts_ok": g["counts_ok"], "status_after_restore": g["status_after_restore"]}))


# ================================================================ S3
def collect_count(files: list[str]) -> int:
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        *files], cwd=ROOT, capture_output=True, text=True)
    return sum(1 for line in r.stdout.splitlines() if "::" in line)


def s3(a) -> None:
    gates = Path(a.gates)
    g = {}
    n_new = collect_count(NEW_TEST_FILES)
    xml = gates / "pytest_junit.xml"
    t0 = time.time()
    print("$ python -m pytest -q -rfEs", flush=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider",
                        f"--junitxml={xml}"], cwd=ROOT)
    root = ET.parse(xml).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    passed = tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"]
    expected = EXPECTED_BASE_TESTS + n_new
    g["pytest"] = {**tot, "passed": passed, "new_tests": n_new, "expected_passed": expected,
                   "exit_code": r.returncode, "seconds": time.time() - t0,
                   "ok": tot["failures"] == 0 and tot["errors"] == 0 and tot["skipped"] == 0
                   and passed == expected}

    # B3 replay on the v4 test set, against the committed parquet: exact
    from phantomjam.idm_replay import load_idm_parameters, replay_event_pair
    from phantomjam.mlp_replay import group_pairs, load_test_events, replay_checkpoint_dir
    pairs = pd.read_parquet(ROOT / "Data/processed/astazero/pairs.parquet")
    test = load_test_events()
    groups = group_pairs(pairs)
    params = load_idm_parameters()
    dh = []
    for _, ev in test.iterrows():
        key = (str(ev["run_id"]), str(ev["file"]), int(ev["position"]), str(ev["controller_type"]))
        dh.append(replay_event_pair(groups[key], ev, params[key[3]])[0])
    mine = test[["event_id", "position"]].assign(Dhat_new=dh)
    com = pd.read_parquet(ROOT / "Results/models/baseline3_idm/baseline3_dhat_amendment3_test.parquet")
    m = mine.merge(com[["event_id", "position", "Dhat"]], on=["event_id", "position"], how="outer",
                   validate="one_to_one")
    g["b3"] = {"pairs": int(len(m)), "max_abs_diff": maxdiff(m["Dhat_new"], m["Dhat"])}
    g["b3"]["ok"] = len(m) == 84 and g["b3"]["max_abs_diff"] == 0.0
    print("B3 replay:", g["b3"], flush=True)

    # the 15 monotone checkpoints (main model early) against the committed D_hat: < 1e-6
    reg = replay_checkpoint_dir(MAIN_DIR)
    com5 = pd.read_parquet(MAIN_DIR / "baseline5_dhat_amendment3_test.parquet")
    cols = [f"D_hat_seed_{s}" for s in range(5)] + ["D_hat_ensemble"]
    mm = reg[["event_id", "pair_id", *cols]].merge(com5[["event_id", "pair_id", *cols]],
                                                  on=["event_id", "pair_id"], suffixes=("_new", ""),
                                                  validate="one_to_one")
    diffs = {c: maxdiff(mm[c + "_new"], mm[c]) for c in cols}
    g["monotone"] = {"pairs": int(len(mm)), "max_abs_diff": diffs,
                     "ok": len(mm) == 84 and max(diffs.values()) < 1e-6}
    print("monotone checkpoints:", g["monotone"], flush=True)
    out = Path(a.out_root) / "Results/baselines_scores"
    out.mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / "dhat_v4_main_early.csv", index=False, lineterminator="\n")
    g["ok"] = bool(g["pytest"]["ok"] and g["b3"]["ok"] and g["monotone"]["ok"])
    jdump(gates / "s3.json", g)
    if not g["ok"]:
        raise GateFailure("S3 gates failed: " + json.dumps(
            {"pytest": {k: g["pytest"][k] for k in ("tests", "failures", "errors", "skipped", "passed",
                                                    "expected_passed")},
             "b3": g["b3"], "monotone": g["monotone"]}, default=_json_default))


# ================================================================ S5
def load_models(out_root: Path):
    from phantomjam.mlp_replay import load_model
    b5 = {t: load_model(out_root / B5_REL / f"{t}_seed_0.pt")[0] for t in TYPES}
    main = {s: {t: load_model(MAIN_DIR / f"{t}_seed_{s}.pt")[0] for t in TYPES} for s in range(5)}
    return b5, main


def score_rows(version: str, analysis: str, tables: dict, note: str) -> pd.DataFrame:
    rows = []
    for key, tab in tables.items():
        if isinstance(tab, str):
            rows.append({"version": version, "analysis": analysis, "predictor": NAMES[key], "key": key,
                         "group": "overall", "status": tab, "note": note})
            continue
        for grp, r in tab.iterrows():
            rows.append({"version": version, "analysis": analysis, "predictor": NAMES[key], "key": key,
                         "group": grp, **r.to_dict(), "status": "ok", "note": note})
    return pd.DataFrame(rows)


def b12_predictions(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    from phantomjam.baselines_12 import fit_baseline1, fit_baseline2, predict_baseline1, predict_baseline2
    out, meta = {}, {}
    try:
        rates, pooled = fit_baseline1(train)
        p = predict_baseline1(test, rates, pooled)
        out["B1"] = p["D_hat"].to_numpy()
        meta["B1"] = {"type_rates": {str(k): float(v) for k, v in rates.items()}, "pooled": pooled}
    except Exception as e:
        meta["B1"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        h, ba, n = fit_baseline2(train)
        p = predict_baseline2(test, h)
        s = test[["event_id", "pair_id"]].merge(p, on=["event_id", "pair_id"], how="left")
        out["B2"] = s["D_hat"].to_numpy()
        meta["B2"] = {"h_star": h, "train_bacc": ba, "train_pairs": n}
    except Exception as e:
        meta["B2"] = {"error": f"{type(e).__name__}: {e}"}
    return out, meta


def replay_all(rep, version: str, events: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, dict]:
    """D_hat columns B3, B4 (+ per seed), B5reg, main seeds and mean via version_replay."""
    from phantomjam.mlp_replay import accel_fn_from_model
    from phantomjam.version_replay import b4_rng, idm_accel, idm_ar1_accel, replay_table
    idm, b4p, b5, main = models["idm"], models["b4"], models["b5"], models["main"]
    wide = pd.DataFrame(index=range(len(events)))
    diag = {}

    def put(key, r):
        wide[key] = r["D_hat"].to_numpy()
        diag[key] = {"errors": int((r["replay_status"] != "ok").sum()),
                     "first_error": next((s for s in r["replay_status"] if s != "ok"), None),
                     "still_falling": int(np.nansum(r["sim_still_falling"].astype(float))),
                     "nonpositive_gap_samples": int(np.nansum(r["nonpositive_gaps"].astype(float)))}

    t0 = time.time()
    put("B3", replay_table(rep, version, events, lambda k, ct: idm_accel(idm[ct])))
    for s in range(20):
        put(f"B4_seed_{s}", replay_table(
            rep, version, events,
            lambda k, ct, s=s: idm_ar1_accel(b4p[ct]["idm"], b4p[ct]["rho"], b4p[ct]["sigma"], b4_rng(s, k))))
    seeds = wide[[f"B4_seed_{s}" for s in range(20)]]
    wide["B4"] = seeds.mean(axis=1, skipna=True)
    wide["B4_valid_seeds"] = seeds.notna().sum(axis=1)
    put("B5reg", replay_table(rep, version, events, lambda k, ct: accel_fn_from_model(b5[ct])))
    for s in range(5):
        put(f"main_s{s}", replay_table(rep, version, events,
                                       lambda k, ct, s=s: accel_fn_from_model(main[s][ct])))
    wide["main_mean"] = wide[MAIN_SEEDS].mean(axis=1)
    diag["seconds"] = time.time() - t0
    return wide, diag


def s5(a) -> None:
    from phantomjam.evaluate import pass1_v2, score, score_v2, spearman
    from phantomjam.idm_ar1_replay import load_model_parameters
    from phantomjam.idm_replay import load_idm_parameters
    from phantomjam.mlp_replay import accel_fn_from_model, group_pairs, replay_events
    from phantomjam.version_replay import Replayer, load_version_events

    out_root = Path(a.out_root)
    out = out_root / "Results/baselines_scores"
    out.mkdir(parents=True, exist_ok=True)
    kw = eval_kw()
    pairs = pd.read_parquet(ROOT / "Data/processed/astazero/pairs.parquet")
    b5, main = load_models(out_root)
    models = {"idm": load_idm_parameters(), "b4": load_model_parameters(), "b5": b5, "main": main}
    summary = {"smoke": a.smoke, "eval": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}}

    # ---------------------------------------------------------------- v4, primary
    ev4 = load_version_events("v4")
    test4 = ev4[ev4["split"] == "test"].reset_index(drop=True)
    if a.smoke:
        test4 = test4[test4["scored"].astype(bool) & test4["D"].notna()].head(3).reset_index(drop=True)
    keys = ["event_id", "pair_id"]
    w4 = test4[["event_id", "pair_id", "position", "controller_type", "D", "label", "scored",
                "lead_depth"]].copy()
    b1 = pd.read_csv(ROOT / "Results/baselines_12/baseline1_predictions_test.csv")
    b2 = pd.read_csv(ROOT / "Results/baselines_12/baseline2_predictions_test.csv")
    b3 = pd.read_parquet(ROOT / "Results/models/baseline3_idm/baseline3_dhat_amendment3_test.parquet")
    b4 = pd.read_parquet(ROOT / "Results/models/baseline4_idm_ar1/baseline4_dhat_amendment3_test.parquet")
    me = pd.read_csv(out / "dhat_v4_main_early.csv")
    for key, df, col in (("B1", b1, "D_hat"), ("B2", b2, "D_hat"),
                         ("B3", b3.assign(pair_id=b3["position"]), "Dhat"),
                         ("B4", b4.assign(pair_id=b4["position"]), "Dhat")):
        w4 = w4.merge(df[keys + [col]].rename(columns={col: key}), on=keys, how="left", validate="one_to_one")
    w4 = w4.merge(me[keys + [f"D_hat_seed_{s}" for s in range(5)] + ["D_hat_ensemble"]].rename(
        columns={**{f"D_hat_seed_{s}": f"main_s{s}" for s in range(5)}, "D_hat_ensemble": "main_mean"}),
        on=keys, how="left", validate="one_to_one")
    t0 = time.time()
    r = replay_events({t: accel_fn_from_model(b5[t]) for t in TYPES}, pairs, test4, group_pairs(pairs))
    w4["B5reg"] = r["D_hat"].to_numpy()
    w4["B5reg_nonpositive_gaps"] = r["nonpositive_gaps"].to_numpy()
    w4["B5reg_replay_status"] = r["replay_status"].to_numpy()
    summary["v4_b5reg_replay_s"] = time.time() - t0
    w4.to_csv(out / "dhat_v4_final.csv", index=False, lineterminator="\n")
    scored_mask = w4["scored"].astype(bool) & w4["D"].notna()
    missing = {k: int(w4.loc[scored_mask, k].isna().sum()) for k in ORDER}
    if any(missing.values()):
        raise RuntimeError(f"v4 D_hat missing for some test pairs: {missing}")
    tables = {}
    for key in ORDER:
        tables[key] = score_v2(w4[keys + [key]].rename(columns={key: "D_hat"}), test4, **kw)
    verdict = pass1_v2(tables["main_mean"], {k: tables[k] for k in BASELINES})
    verdict["per_seed"] = {k: pass1_v2(tables[k], {b: tables[b] for b in BASELINES}) for k in MAIN_SEEDS}
    for k in MAIN_SEEDS:
        verdict["per_seed"][k].pop("within_type", None)
    verdict["rule"] = ("amendment 3 (A11) with A3 and A7: judged on the pooled AstaZero v4 test set; "
                       "passed if the main model's Spearman lower bound > 0 and its point estimate is "
                       "above every baseline's pooled point estimate (B1 to B4 and registered B5)")
    verdict["primary_predictor"] = NAMES["main_mean"]
    jdump(out / "pass1_v4_verdict.json", verdict)
    full = score_rows("v4", "amended analysis (3), primary", tables, "Pass 1 primary (A11)")
    full.to_csv(out / "pass1_v4_final_by_type.csv", index=False, lineterminator="\n")
    full[full["group"] == "overall"].to_csv(out / "pass1_v4_final.csv", index=False, lineterminator="\n")
    summary["v4_verdict"] = {k: verdict[k] for k in ("passed", "lower_bound_above_0", "beats", "reason")}
    print("v4 Pass 1:", json.dumps(summary["v4_verdict"], default=_json_default), flush=True)

    # within-type Spearman, v4, EXPLORATORY
    rows = []
    scored4 = w4[w4["scored"].astype(bool) & w4["D"].notna()]
    for key in ["B2", "B3", "B4", "B5reg", "main_mean", *MAIN_SEEDS]:
        for grp, g in [("all (pooled)", scored4)] + list(scored4.groupby("controller_type", observed=True)):
            rows.append({"predictor": NAMES[key], "controller_type": grp, "n_pairs": int(len(g)),
                         "n_events": int(g["event_id"].nunique()),
                         "spearman": spearman(g[key].to_numpy(float), g["D"].to_numpy(float)),
                         "note": "EXPLORATORY, not Pass 1; point estimates only"})
    pd.DataFrame(rows).to_csv(out / "within_type_exploratory_v4_final.csv", index=False, lineterminator="\n")

    # ---------------------------------------------------------------- v1 to v3, reported alongside
    rep = Replayer(pairs)
    summary["versions"] = {}
    for version, analysis in (("v1", "registered analysis"), ("v2", "amended analysis"),
                              ("v3", "amended analysis (2)")):
        ev = load_version_events(version)
        train = ev[ev["split"] == "train"]
        test = ev[(ev["split"] == "test") & ev["D"].notna()].reset_index(drop=True)
        if a.smoke:
            test = test[test["scored"].astype(bool)].head(3).reset_index(drop=True)
        wide, diag = replay_all(rep, version, test, models)
        pred12, meta12 = b12_predictions(train, test)
        base = test[["event_id", "pair_id", "position", "controller_type", "D", "label", "scored",
                     "lead_depth"]].copy()
        if version == "v3":
            base["lower_before_cap"] = test["lower_before_cap"].to_numpy()
        for k in ("B1", "B2"):
            base[k] = pred12.get(k, np.full(len(test), np.nan))
        wide = pd.concat([base, wide], axis=1)
        wide.to_csv(out / f"dhat_{version}.csv", index=False, lineterminator="\n")
        tables, scored = {}, test[test["scored"].astype(bool) & test["D"].notna()]
        for key in ORDER:
            pred = wide[keys + [key]].rename(columns={key: "D_hat"})
            sub = pred.merge(scored[keys], on=keys)
            if sub["D_hat"].isna().any():
                tables[key] = f"not scored: {int(sub['D_hat'].isna().sum())} scored pairs without D_hat"
                continue
            if version == "v1":
                tab = score(pred, scored, threshold=1.0, n_boot=kw["n_boot"], ci=kw["ci"], seed=kw["seed"],
                            strata=kw["strata"])
                tab["status_auroc"] = ["not evaluable (one class)" if not np.isfinite(x) else "evaluable"
                                       for x in tab["auroc"]]
            else:
                tab = score_v2(pred, test, **kw)
            tables[key] = tab
        res = score_rows(version, analysis, tables, ALONGSIDE)
        if version == "v3":     # W1 sensitivity (Results/events_v3/deviations.md): flagged pairs left out
            keep = test[~test["lower_before_cap"].astype(bool)]
            sens = {}
            for key in ORDER:
                pred = wide[keys + [key]].rename(columns={key: "D_hat"})
                if isinstance(tables[key], str):
                    sens[key] = tables[key]
                    continue
                sens[key] = score_v2(pred.merge(keep[keys], on=keys), keep, **kw)
            res = pd.concat([res, score_rows(version, analysis + ", W1 sensitivity (lower_before_cap "
                                                                 "pairs left out)", sens, ALONGSIDE)])
        res.to_csv(out / f"pass1_{version}.csv", index=False, lineterminator="\n")
        summary["versions"][version] = {"test_pairs": int(len(test)), "replay": diag, "b12": meta12}
        print(version, "done:", {k: v.get("errors") for k, v in diag.items() if isinstance(v, dict)},
              flush=True)

    # ---------------------------------------------------------------- v4 through version_replay (check)
    wv4, d4 = replay_all(rep, "v4", test4, models)
    chk = w4[keys + ["controller_type", "D", "B3", "B4", "B5reg", "main_mean", *MAIN_SEEDS]].copy()
    for k in ["B3", "B4", "B5reg", "main_mean", *MAIN_SEEDS]:
        chk[f"{k}_simulated_start"] = wv4[k].to_numpy()
    chk.to_csv(out / "dhat_v4_simulated_start_check.csv", index=False, lineterminator="\n")
    cmp = {}
    for k in ["B3", "B4", "B5reg", "main_mean", *MAIN_SEEDS]:
        x = chk[[*keys, k]].rename(columns={k: "D_hat"})
        y = chk[[*keys, f"{k}_simulated_start"]].rename(columns={f"{k}_simulated_start": "D_hat"})
        sx, sy = score_v2(x, test4, **kw).loc["overall"], score_v2(y, test4, **kw).loc["overall"]
        cmp[k] = {"max_abs_diff_D_hat": maxdiff(chk[k], chk[f"{k}_simulated_start"]),
                  "spearman_recorded_start": float(sx["spearman"]),
                  "spearman_simulated_start": float(sy["spearman"]),
                  "lo_simulated_start": float(sy["spearman_lo"]), "hi_simulated_start": float(sy["spearman_hi"])}
    summary["v4_simulated_start_check"] = {"note": "committed v4 replays take the start level from the "
                                                   "recorded foll_start; version_replay from the simulated "
                                                   "speed. Diagnostic only; the primary v4 D_hat is the "
                                                   "committed rule.", "by_predictor": cmp, "replay": d4}
    jdump(out / "pass1_summary.json", summary)


# ================================================================ S6
def s6(a) -> None:
    from phantomjam import closed_loop as cl
    from phantomjam.config import load_config
    from phantomjam.exploratory_r45 import DEFINITIONS
    from phantomjam.idm_ar1_replay import load_model_parameters
    from phantomjam.idm_replay import load_idm_parameters
    from phantomjam.splits import assign_split

    out = Path(a.out_root) / "Results/closed_loop"
    out.mkdir(parents=True, exist_ok=True)
    kw = eval_kw()
    pairs = pd.read_parquet(ROOT / "Data/processed/astazero/pairs.parquet")
    split = assign_split(pairs, load_config("Configs/splits/by_run_time_blocks.toml"))
    win = cl.make_windows(pairs, split, max_per_type=2 if a.smoke else None)
    idm, b4p = load_idm_parameters(), load_model_parameters()
    b5, main = load_models(Path(a.out_root))
    W = cl.WINDOW_SAMPLES
    runs = {}                                          # model -> list of (seed label, metrics)
    t0 = time.time()
    runs["B3"] = [("deterministic", cl.run_model(win, {t: cl.idm_batch(idm[t]) for t in TYPES}))]
    runs["B4"] = []
    for s in range(20):
        noise = {t: cl.ar1_noise(len(win[t]), W - 1, b4p[t]["rho"], b4p[t]["sigma"], s, TYPES.index(t))
                 for t in TYPES}
        runs["B4"].append((str(s), cl.run_model(win, {t: cl.idm_batch(b4p[t]["idm"]) for t in TYPES},
                                                noise)))
    runs["B5reg"] = [("deterministic", cl.run_model(win, {t: cl.torch_batch(b5[t]) for t in TYPES}))]
    runs["main"] = [(str(s), cl.run_model(win, {t: cl.torch_batch(main[s][t]) for t in TYPES}))
                    for s in range(5)]
    sim_s = time.time() - t0
    long, summ = [], []
    for model, lst in runs.items():
        _, wt, wc, wid = lst[0][1]
        for seed, (m, wt_, wc_, wid_) in lst:
            assert (wid_ == wid).all()
            long.append(pd.DataFrame({"model": model, "seed": seed, "window_id": wid, "chunk_id": wc,
                                      "controller_type": wt, **m}))

        def add(label, seed_label, subset):
            stacked = {k: np.stack([x[1][0][k] for x in subset]) for k in cl.METRICS}
            df = cl.summarise(stacked, wt, wc, n_boot=kw["n_boot"], seed=kw["seed"], ci=kw["ci"])
            df.insert(0, "seeds", seed_label)
            df.insert(0, "model", label)
            summ.append(df)
        if model == "B3":
            add(NAMES["B3"], "deterministic (noise off)", lst)
        elif model == "B4":
            add("B4 IDM + AR(1), noise on", "mean of per-seed metrics, seeds 0-19", lst)
        elif model == "B5reg":
            add(NAMES["B5reg"], "deterministic (seed 0)", lst)
        else:
            add("main model early (noise off)", "mean of per-seed metrics, seeds 0-4", lst)
            for x in lst:
                add("main model early (noise off)", f"seed {x[0]}", [x])
    pd.concat(long).to_csv(out / "closed_loop_windows.csv", index=False, lineterminator="\n")
    summary = pd.concat(summ, ignore_index=True)
    summary.to_csv(out / "closed_loop_summary.csv", index=False, lineterminator="\n")
    info = {"windows_per_type": {t: len(win[t]) for t in TYPES},
            "chunks_per_type": {t: int(len(set(win[t].chunk_id))) for t in TYPES},
            "simulation_s": sim_s, "smoke": a.smoke}
    jdump(out / "closed_loop_info.json", info)
    (out / "README.md").write_text(
        "# Closed-loop error (EXPLORATORY)\n\n"
        "**Definition proposed 1 Dec 2026, not agreed by the team. Not part of any pass rule.**\n\n"
        "Definition, word for word:\n\n> " + DEFINITIONS["closed_loop"] + "\n\n"
        "Operational reading: see the docstring of `Src/phantomjam/closed_loop.py` (fixed before any "
        "result).\n\nFiles: `closed_loop_summary.csv` (per model and seed rule, per type and pooled, "
        "with 95% chunk-resampled intervals), `closed_loop_windows.csv` (every window, model and seed), "
        "`closed_loop_info.json` (window and chunk counts).\n\n"
        f"Windows per type: {info['windows_per_type']}; chunks per type: {info['chunks_per_type']}.\n"
        + ("\n**SMOKE RUN: 2 windows per type; numbers are not results.**\n" if a.smoke else ""))
    print("closed loop:", info, flush=True)


# ================================================================ S7
def s7(a) -> None:
    from phantomjam.config import load_config
    from phantomjam.exploratory_r45 import (DEFINITIONS, labelled_pairs, margin_curves, margin_ordering,
                                            median_bootstrap)
    from phantomjam.mlp_replay import load_model
    from phantomjam.version_replay import load_version_events

    out = Path(a.out_root) / "Results/exploratory"
    out.mkdir(parents=True, exist_ok=True)
    kw = eval_kw()
    ev4 = load_version_events("v4")
    res = []
    for reading in ("scored_with_D", "labelled_1.05"):
        d = median_bootstrap(labelled_pairs(ev4, reading), n_boot=kw["n_boot"], seed=kw["seed"], ci=kw["ci"],
                             strata=kw["strata"])
        d.insert(0, "pair_set", reading + (" (primary reading)" if reading == "scored_with_D" else
                                           " (sensitivity)"))
        res.append(d)
    med = pd.concat(res, ignore_index=True)
    r5 = med[med["quantity"].str.contains("human") | med["quantity"].str.startswith("median D, ACC")]
    r5 = r5[~r5["quantity"].str.contains("ACC-min minus ACC-max")]
    r5.to_csv(out / "r5_human_vs_acc.csv", index=False, lineterminator="\n")
    r4 = med[med["quantity"].isin(["median D, ACC-min", "median D, ACC-max",
                                   "median D difference, ACC-min minus ACC-max"])]
    r4.to_csv(out / "r4_headway_ordering_D.csv", index=False, lineterminator="\n")

    stats_cfg = load_config("Configs/stats.toml")
    stats = json.loads((ROOT / stats_cfg["paths"]["out"]).read_text())
    pairs = pd.read_parquet(ROOT / "Data/processed/astazero/pairs.parquet", columns=["controller_type", "v"])
    sb = stats_cfg["speed_bins"]
    main = {(t, s): load_model(MAIN_DIR / f"{t}_seed_{s}.pt")[0].double().eval()
            for t in TYPES for s in range(5)}
    b5 = {(t, 0): load_model(Path(a.out_root) / B5_REL / f"{t}_seed_0.pt")[0].double().eval() for t in TYPES}
    summ = {}
    for label, models in (("main model early (seeds 0-4)", main),
                          ("B5 registered (seed 0), READOUT ONLY", b5)):
        curves = margin_curves(models, pairs, stats, sb["width"], sb["min_rows_per_bin"])
        cases, s = margin_ordering(curves)
        tag = "main_early" if label.startswith("main") else "b5_registered"
        curves.to_csv(out / f"margin_curves_{tag}.csv", index=False, lineterminator="\n")
        cases.to_csv(out / f"r4_margin_cases_{tag}.csv", index=False, lineterminator="\n")
        summ[label] = s
    jdump(out / "r4_margin_ordering.json", summ)
    lines = ["# R4 and R5 (EXPLORATORY)", "",
             "**Definitions proposed 1 Dec 2026, not agreed by the team. Not part of any pass rule.**", "",
             "## Definitions used, word for word", ""]
    for k in ("R5", "R4", "closed_loop"):
        lines += [f"**{k}.** {DEFINITIONS[k]}", ""]
    lines += ["## Operational readings (fixed before any result)", "",
              "See the docstrings of `Src/phantomjam/exploratory_r45.py` (R4, R5) and "
              "`Src/phantomjam/closed_loop.py` (closed-loop error). In short: the primary R5/R4 pair set "
              "is every v4 AstaZero pair that is scored and has a measured D (dead band included, all "
              "splits); the stricter set (grows / dies label at 1.05 only) is a sensitivity. Event "
              "bootstrap: 1000 resamples, seed 0, events drawn within vehicle x setting strata per type. "
              "A margin case is one (speed bin, seed) in which both ACC-min and ACC-max have an "
              "equilibrium in their gap band.", "",
              "## Files", "",
              "- `r5_human_vs_acc.csv`: median D per type and human minus each ACC type (both pair sets).",
              "- `r4_headway_ordering_D.csv`: median D of ACC-min and ACC-max and their difference.",
              "- `r4_margin_ordering.json`, `r4_margin_cases_*.csv`, `margin_curves_*.csv`: margin "
              "ordering for the main model early (every seed) and, as a readout only, registered B5.", ""]
    if a.smoke:
        lines += ["**SMOKE RUN: B5 was trained for 1 epoch; its readout is not a result.**", ""]
    (out / "README.md").write_text("\n".join(lines))
    print("R4/R5:", json.dumps(summ, default=_json_default), flush=True)


# ================================================================ report
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    if df is None or not len(df):
        return "(none)\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + " --- |" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def ci(r, k, fmt="{:.3f}") -> str:
    lo, hi = r.get(f"{k}_lo", np.nan), r.get(f"{k}_hi", np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return f"{fmt.format(lo)} to {fmt.format(hi)}"


STATIC_DEVIATIONS = [
    "Progress tracker: the run summary is appended as a numbered subsection of section 8 (section 8 "
    "already holds the session-5 note that introduced this job), not as a new section 8.",
    "Frame equality (S1 pair table, S2 v4 events) is checked bit for bit first; if that fails, a frame "
    "that is equal in every non-float column and within 1e-9 absolute in every float column still "
    "passes, and the report says it was not bit-identical (cross-machine float noise).",
    "S2 gates v1 to v3 on byte identity of the rebuilt Results/events*/astazero/summary.md with the "
    "committed files AND on the HANDOFF.md pickup-check counts recomputed from the rebuilt tables. The "
    "rebuild rewrites frozen files under Results/events*/; they are restored with git checkout before "
    "anything else runs, and the gate requires a clean status afterwards.",
    "v1 to v3 D_hat (phantomjam.version_replay): the version's own measure function runs on the simulated "
    "speed, so the start level is the simulated mean over [window_start, t_fall). The committed v4 "
    "replays (idm_replay, mlp_replay) use the recorded foll_start. The primary v4 table keeps the "
    "committed rule; v4 through version_replay is reported as a diagnostic (pass1_summary.json, "
    "dhat_v4_simulated_start_check.csv).",
    "v3: a simulated speed still falling at the cap keeps its lowest speed and is counted (the rule the "
    "config fixes for v4, still_falling_amended_3). HANDOFF.md left this open for v3 and asked for it to "
    "be written into Configs/baselines.toml; this job does not edit Configs/, so it is recorded here.",
    "v1 to v3: B1 and B2 are refitted on each version's own training labels (fit_baseline1/2 of "
    "baselines_12.py); B3, B4, registered B5 and the main model are not refitted. B4 uses its committed "
    "noise rule and stream (SeedSequence([seed, row number]) over that version's test rows).",
    "R5/R4 'labelled pairs' read as scored pairs with a measured D (dead band included); the stricter "
    "reading (grows/dies at 1.05 only) is reported alongside. Closed-loop 'completed' read as: every "
    "simulated state of the window is finite.",
    "Smoke mode runs S1 to S3 in full (they are the gates); only S4 to S6 are cut down.",
    "Within-type Spearman (v4, exploratory) is written to within_type_exploratory_v4_final.csv; the "
    "earlier within_type_exploratory.csv is left as committed.",
]


def report(a) -> None:
    run_dir, out_root, gates = Path(a.run_dir), Path(a.out_root), Path(a.gates)
    rid = a.run_id

    def rj(p):
        p = Path(p)
        return json.loads(p.read_text()) if p.exists() else {}
    env, timings = rj(run_dir / "env.json"), rj(run_dir / "timings.json")
    cfgrun = rj(run_dir / "run_config.json")
    g1, g2, g3 = rj(gates / "s1.json"), rj(gates / "s2.json"), rj(gates / "s3.json")
    bs = out_root / "Results/baselines_scores"
    L = [f"# Colab run {rid}", ""]
    if a.smoke:
        L += ["**SMOKE RUN.** 1 epoch per type, 3 test pairs per version, 2 closed-loop windows per type. "
              "Nothing here is a result. Written to Drive only; nothing was committed.", ""]
    L += ["Produced by `Jobs/colab/person2_job.py` (stages in `Jobs/colab/person2_stages.py`). "
          "Pass 1 primary: v4 D, pooled AstaZero test set (amendment 3, A11; A3 scoring; A7 judging). "
          "v3, v2 and v1 are reported alongside. Closed-loop error, R4 and R5 are EXPLORATORY "
          "(definitions proposed 1 Dec 2026, not agreed).", "",
          "## What ran", "",
          f"- Clone HEAD: `{env.get('clone_head', '?')}` on `{env.get('branch', '?')}`",
          f"- Arguments: `{cfgrun.get('argv', '?')}`",
          f"- Python {env.get('python', '?')}; numpy {env.get('numpy', '?')}, pandas {env.get('pandas', '?')}, "
          f"scipy {env.get('scipy', '?')}, pyarrow {env.get('pyarrow', '?')}, scikit-learn "
          f"{env.get('sklearn', '?')}, torch {env.get('torch', '?')} (CUDA {env.get('torch_cuda', '?')})",
          f"- GPU: {env.get('gpu_name', 'none')}; CPU count {env.get('cpu_count', '?')}", ""]
    L += ["## Timings (wall clock, s)", "",
          md_table(pd.DataFrame([{"stage": k, "seconds": v.get("seconds", np.nan),
                                  "status": v.get("status", "")} for k, v in timings.items()]), "{:.0f}")]
    L += ["## Gates", ""]
    if g1:
        L += [f"- S1 raw files: {g1['raw_files']} files, {g1['raw_bytes']:,} bytes "
              f"(expected 13, 100,488,029): {'pass' if g1['raw_ok'] else 'FAIL'}",
              f"- S1 pair table rebuilt from raw: {g1.get('pairs_rows_rebuilt')} rows vs reference "
              f"{g1.get('pairs_rows_reference')}: {g1.get('pairs_compare', {}).get('detail', '')} -> "
              f"{'pass' if g1.get('ok') else 'FAIL'}",
              f"- S1 (info) rebuilt drop report identical to committed: "
              f"{g1.get('drop_report_identical_to_committed_info_only')}"]
    if g2:
        L += [f"- S2 rebuilt v4 vs frozen events_v4.parquet: {g2['v4_vs_frozen']['detail']}",
              f"- S2 summary.md identical to committed: {g2['summary_md_identical']}",
              f"- S2 HANDOFF counts match: {g2['counts_ok']} -> {'pass' if g2.get('ok') else 'FAIL'}"]
        L += ["", md_table(pd.DataFrame(g2["counts"]).T.reset_index().rename(columns={"index": "version"}),
                           "{:.0f}")]
    if g3:
        p = g3["pytest"]
        L += [f"- S3 pytest: {p['passed']} passed, {p['failures']} failed, {p['errors']} errors, "
              f"{p['skipped']} skipped (expected {p['expected_passed']} = 104 + {p['new_tests']} new): "
              f"{'pass' if p['ok'] else 'FAIL'}",
              f"- S3 B3 replay vs committed: max abs diff {g3['b3']['max_abs_diff']} over "
              f"{g3['b3']['pairs']} pairs: {'pass' if g3['b3']['ok'] else 'FAIL'}",
              f"- S3 15 monotone checkpoints vs committed: max abs diff "
              f"{max(g3['monotone']['max_abs_diff'].values()):.2e}: {'pass' if g3['monotone']['ok'] else 'FAIL'}"]
    L += [""]
    # S4
    L += ["## Registered Baseline 5 training (S4)", ""]
    recs = []
    for t in TYPES:
        r = rj(out_root / B5_REL / f"run_record_{t}.json")
        if r:
            best = min(r["history"], key=lambda h: h["val_total"]) if r.get("history") else {}
            recs.append({"type": t, "epochs": r.get("epochs_run"), "best epoch": best.get("epoch"),
                         "best val total": r.get("best_val_total"), "runtime s": r.get("runtime_s"),
                         "device": f"{r.get('device')} ({r.get('device_name', '?')})",
                         "commit": str(r.get("git_commit", ""))[:7],
                         "rows train/val/buffer": "/".join(str(r["rows"][k]) for k in ("train", "validation",
                                                                                          "buffer"))})
    L += [md_table(pd.DataFrame(recs), "{:.4f}")]
    # S5
    L += ["## Pass 1, v4 (amended analysis (3), primary)", ""]
    if (bs / "pass1_v4_final.csv").exists():
        p = pd.read_csv(bs / "pass1_v4_final.csv")
        tab = pd.DataFrame([{"predictor": r["predictor"], "n pairs": int(r["n_pairs"]),
                             "events": int(r["n_units"]), "Spearman": r["spearman"],
                             "95% interval": ci(r, "spearman"), "MAE": r["mae"], "MAE interval": ci(r, "mae")}
                            for _, r in p.iterrows()])
        L += [md_table(tab)]
        v = rj(bs / "pass1_v4_verdict.json")
        L += [f"**Amendment 3 verdict (main model early, 5-seed mean): "
              f"{'PASSED' if v.get('passed') else ('UNDECIDED' if v.get('passed') is None else 'NOT PASSED')}.** "
              f"Lower bound above 0: {v.get('lower_bound_above_0')}. Beats each baseline (pooled point "
              f"estimate): {v.get('beats')}. Rule: {v.get('rule')}.", "",
              "Per seed (same rule, reported so the seed-mean rule can be checked): "
              + "; ".join(f"{k}: {'passed' if x.get('passed') else 'not passed'}"
                          for k, x in v.get("per_seed", {}).items()), ""]
        L += ["No AUROC: the pooled v4 test set does not meet the small-type rule (X1).", ""]
        if (bs / "within_type_exploratory_v4_final.csv").exists():
            w = pd.read_csv(bs / "within_type_exploratory_v4_final.csv")
            piv = w.pivot_table(index="predictor", columns="controller_type", values="spearman",
                                sort=False).reset_index()
            L += ["### Within-type Spearman, v4 (EXPLORATORY, not Pass 1, point estimates)", "",
                  md_table(piv)]
    for version, title in (("v3", "amended analysis (2)"), ("v2", "amended analysis"),
                           ("v1", "registered analysis")):
        f = bs / f"pass1_{version}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f)
        p = p[p["group"] == "overall"]
        L += [f"## Pass 1, {version} ({title}): {ALONGSIDE}", ""]
        if version == "v1":
            tab = pd.DataFrame([{"predictor": r["predictor"],
                                 "pairs (grow/die)": f"{r.get('n_grow', '')}/{r.get('n_die', '')}",
                                 "AUROC": r.get("auroc", np.nan), "95% interval": ci(r, "auroc"),
                                 "status": (r["status_auroc"] if isinstance(r.get("status_auroc"), str)
                                            else r["status"])}
                                for _, r in p.iterrows()])
        else:
            tab = pd.DataFrame([{"set": r["analysis"].split(", ", 1)[1] if ", W1" in r["analysis"] else "all",
                                 "predictor": r["predictor"], "n pairs": r.get("n_pairs", np.nan),
                                 "Spearman": r.get("spearman", np.nan), "95% interval": ci(r, "spearman"),
                                 "MAE": r.get("mae", np.nan),
                                 "AUROC": r.get("auroc", np.nan) if r.get("auroc_reported") is True
                                 or str(r.get("auroc_reported")) == "True" else "not reported (small-type rule)",
                                 "status": r["status"]} for _, r in p.iterrows()])
        L += [md_table(tab)]
    sj = rj(bs / "pass1_summary.json")
    if sj.get("v4_simulated_start_check"):
        c = sj["v4_simulated_start_check"]["by_predictor"]
        L += ["### v4 through version_replay (simulated start level; diagnostic only)", "",
              md_table(pd.DataFrame([{"predictor": NAMES.get(k, k), **x} for k, x in c.items()]), "{:.4g}")]
    if sj.get("versions"):
        rows = []
        for v, d in sj["versions"].items():
            for k, x in d["replay"].items():
                if isinstance(x, dict) and not k.startswith("B4_seed"):
                    rows.append({"version": v, "predictor": k, **x})
        L += ["### Replay counts per version (errors, simulated still falling, non-positive gap samples)",
              "", md_table(pd.DataFrame(rows), "{:.0f}")]
    # S6
    f = out_root / "Results/closed_loop/closed_loop_summary.csv"
    if f.exists():
        c = pd.read_csv(f)
        c = c[~c["seeds"].astype(str).str.startswith("seed ")]
        tab = pd.DataFrame([{"model": r["model"], "seeds": r["seeds"], "group": r["group"],
                             "windows": int(r["n_windows"]),
                             "gap RMSE m": f"{r['gap_rmse']:.2f} ({ci(r, 'gap_rmse', '{:.2f}')})",
                             "speed RMSE m/s": f"{r['speed_rmse']:.3f} ({ci(r, 'speed_rmse')})",
                             "collision share": f"{r['collision']:.3f} ({ci(r, 'collision')})",
                             "completed share": f"{r['completed']:.3f}"} for _, r in c.iterrows()])
        L += ["## Closed-loop error (EXPLORATORY; definition proposed 1 Dec 2026, not agreed)", "",
              md_table(tab), "Per-seed rows for the main model: `Results/closed_loop/closed_loop_summary.csv`.", ""]
    # S7
    ex = out_root / "Results/exploratory"
    if (ex / "r5_human_vs_acc.csv").exists():
        r5 = pd.read_csv(ex / "r5_human_vs_acc.csv")
        r4 = pd.read_csv(ex / "r4_headway_ordering_D.csv")
        mo = rj(ex / "r4_margin_ordering.json")
        def fmt(d):
            return pd.DataFrame([{"pair set": r["pair_set"], "quantity": r["quantity"],
                                  "estimate": r["estimate"], "95% interval": f"{r['lo']:.3f} to {r['hi']:.3f}",
                                  "pairs": int(r["n_pairs"]), "events": int(r["n_events"])}
                                 for _, r in d.iterrows()])
        L += ["## R5 human vs ACC (EXPLORATORY)", "", md_table(fmt(r5)),
              "## R4 headway ordering (EXPLORATORY)", "", md_table(fmt(r4))]
        for k, s in mo.items():
            L += [f"- Margin ordering, {k}: m(ACC-min) < m(ACC-max) in {s['min_below_max']} of {s['cases']} "
                  f"bin x seed cases (share {s['share']:.3f}); bins {s['speed_bins']}."]
        L += [""]
    L += ["## Deviations from the job prompt and readings", ""]
    L += [f"- {x}" for x in STATIC_DEVIATIONS]
    for x in cfgrun.get("runtime_notes", []):
        L += [f"- {x}"]
    L += [""]
    docs = out_root / "Docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / f"colab_run_{rid}.md").write_text("\n".join(L))

    # progress-tracker subsection (heading number filled in by the job)
    P = [f"### 8.N Colab run {rid} (written by the job)", "",
         f"Full report: `Docs/colab_run_{rid}.md`. Clone HEAD `{str(env.get('clone_head', '?'))[:7]}`, "
         f"GPU {env.get('gpu_name', 'none')}, torch {env.get('torch', '?')}.", ""]
    if g1 and g2 and g3:
        P += [f"Gates: raw files and pair table {'pass' if g1.get('ok') else 'FAIL'}; events v1 to v4 "
              f"{'pass' if g2.get('ok') else 'FAIL'}; pytest {g3['pytest']['passed']} passed "
              f"({'pass' if g3['pytest']['ok'] else 'FAIL'}); B3 replay max diff {g3['b3']['max_abs_diff']}; "
              f"monotone checkpoints max diff {max(g3['monotone']['max_abs_diff'].values()):.1e}.", ""]
    if recs:
        P += ["Registered B5 trained (seed 0): " + "; ".join(
            f"{r['type']} {r['epochs']} epochs (best {r['best epoch']})" for r in recs) + ".", ""]
    if (bs / "pass1_v4_final.csv").exists():
        p = pd.read_csv(bs / "pass1_v4_final.csv")
        P += ["Pass 1, v4 pooled test (84 pairs, 21 events):", "",
              md_table(pd.DataFrame([{"predictor": r["predictor"], "Spearman": r["spearman"],
                                      "95% interval": ci(r, "spearman"), "MAE": r["mae"]}
                                     for _, r in p.iterrows()]))]
        v = rj(bs / "pass1_v4_verdict.json")
        P += [f"Amendment 3 verdict: **{'passed' if v.get('passed') else 'not passed'}** (lower bound > 0: "
              f"{v.get('lower_bound_above_0')}; beats: {v.get('beats')}).", ""]
    P += ["v1 to v3 scores (reported alongside), within-type, closed-loop error, R4 and R5 (exploratory): "
          "see the full report and `Results/baselines_scores/`, `Results/closed_loop/`, "
          "`Results/exploratory/`.", ""]
    (out_root / "progress_section.md").write_text("\n".join(P))
    print("report written:", docs / f"colab_run_{rid}.md", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["s1", "s2", "s3", "s5", "s6", "s7", "report"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--tmp", default="/content/p2_local/tmp")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--run-dir", default="")
    a = ap.parse_args()
    Path(a.gates).mkdir(parents=True, exist_ok=True)
    Path(a.tmp).mkdir(parents=True, exist_ok=True)
    try:
        {"s1": s1, "s2": s2, "s3": s3, "s5": s5, "s6": s6, "s7": s7, "report": report}[a.stage](a)
    except GateFailure as e:
        print(f"GATE FAILED: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
