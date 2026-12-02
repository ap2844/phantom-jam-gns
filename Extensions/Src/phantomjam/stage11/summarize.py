"""python -m phantomjam.stage11.summarize [--out Results/stage11] [--n-boot 1000]

Builds <out>/STAGE11_REPORT.md (+ paired_diffs.json, tables.json): Track A / Track B tables on dev ensemble, leave-one-run-out
CV-dev and test, all pre-declared paired diffs with 95% CIs (stage-0 strict paired event bootstrap), and the mechanical verdicts.
Test is reported, never used to decide the Track-B tie / SOTA rules (these use CV-dev + dev-ens; see `verdicts`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage10 import evalcore as E
from phantomjam.stage10.summarize import GROUPS, Bundle, collisions, f3, load_bundle, paired, req, score
from phantomjam.stage11.sweep import OUT, WORK
from phantomjam.stage6.common import mean_within_spearman, vehicle_table

KEY = E.KEY
R = WORK / "Results"
TRACK_A = ["cf-stability", "cf-MLP-jac", "U-roll", "IDM-type"]
TRACK_B = ["V-ft", "cf-V-ft", "IDM-veh"]


# ------------------------------------------------------------------ bundles
def load_all(out: Path, events: pd.DataFrame) -> dict:
    o = {
        "U-roll": load_bundle("U-roll", R / "stage1" / "predictions", R / "stage4" / "cv" / "predictions", "U-roll"),
        "V-ft": load_bundle("V-ft", R / "stage6" / "predictions", R / "stage6" / "cv" / "predictions", "V-ft"),
        "cf-MLP-jac": load_bundle("cf-MLP-jac", R / "stage5" / "predictions", out / "cv" / "predictions", "cf-MLP-jac"),
    }
    for rid in ("cf-V-ft", "IDM-type", "IDM-veh"):
        o[rid] = load_bundle(rid, out / "predictions", out / "cv" / "predictions", rid)
    try:
        from phantomjam.stage0 import comparators as cm
        cf, info = cm.load_cf_baseline(events[events.split == "test"])
        if cf is not None:
            cf = cf.copy()
            cf["failed"] = ~np.isfinite(cf["D_hat"].to_numpy(float))
            o["cf-stability"] = Bundle("cf-stability", {"ens": cf}, {})
    except Exception:                       # noqa: BLE001
        pass
    return o


# ------------------------------------------------------------------ metrics
def rmse_means(pred, ev):
    if pred is None or "gap_rmse" not in pred:
        return (np.nan, np.nan)
    m = req(ev)[KEY].merge(pred, on=KEY, how="left")
    return float(np.nanmean(m.gap_rmse.astype(float))), float(np.nanmean(m.speed_rmse.astype(float)))


def e2(pred, ev, name):
    if pred is None or "follower_vehicle" not in ev:
        return np.nan
    vt = vehicle_table(pred, ev, name)
    return float(mean_within_spearman(vt).iloc[-1, -1]) if len(vt) else np.nan


def coll_cv(b: Bundle, dev) -> int | None:
    seeds = b.seeds(True)
    if not seeds:
        return None
    r = req(dev)[KEY]
    return int(sum(b.cv[s].merge(r, on=KEY)["non_positive_gap"].astype(bool).sum() for s in seeds))


def metrics(b: Bundle, events: pd.DataFrame) -> dict:
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    dt = events[events.split.isin(["train", "val", "test"])]
    r = {"name": b.name, "n_seeds": len(b.seeds()), "n_cv_seeds": len(b.seeds(True))}
    for tag, ev, d in (("dev", dev, b.full), ("cv", dev, b.cv), ("test", test, b.full)):
        p = d.get("ens")
        r[tag] = {"score": score(p, ev) if p is not None else None,
                  "rmse": rmse_means(p, ev), "e2": e2(p, ev, b.name)}
    if b.name == "cf-stability":                                  # test-only supplied predictions
        for t in ("dev", "cv"):
            r[t] = {"score": None, "rmse": (np.nan, np.nan), "e2": np.nan}
    r["coll"] = {"dev+test": collisions(b, dt) if b.seeds() else None, "cv": coll_cv(b, dev)}
    return r


def row_md(m: dict, tag: str) -> str:
    t = m[tag]
    sc = t["score"]
    if sc is None:
        return f"| {m['name']} | " + " | ".join(["n/a"] * 10) + " |"
    rho = [f3(sc[g][0]) for g in GROUPS]
    mae = [f3(sc[g][1]) for g in GROUPS]
    coll = m["coll"]["cv"] if tag == "cv" else m["coll"]["dev+test"]
    gap, spd = t["rmse"]
    return (f"| {m['name']} | " + " | ".join(rho) + " | " + " / ".join(mae[1:]) + f" | {mae[0]} | {'n/a' if coll is None else coll} | "
            f"{sc['nfail']} | {f3(gap) if np.isfinite(gap) else 'n/a'} | {f3(spd) if np.isfinite(spd) else 'n/a'} | {f3(t['e2'])} |")


HEAD = ("| model | rho pooled | rho human | rho ACC-min | rho ACC-max | MAE h / min / max | MAE pooled | collisions | non-finite | "
        "gap RMSE (m) | speed RMSE (m/s) | E2 |\n|" + "---|" * 12)


# ------------------------------------------------------------------ paired diffs
COMPARISONS = [
    # (id, a, b, splits, group of the plan)
    ("B1", "V-ft", "cf-V-ft", ("dev", "cv", "test"), "B"),
    ("B2", "V-ft", "IDM-veh", ("dev", "cv", "test"), "B"),
    ("A1", "U-roll", "cf-stability", ("test",), "A"),
    ("A2", "U-roll", "cf-MLP-jac", ("dev", "cv", "test"), "A"),
    ("A3", "U-roll", "IDM-type", ("dev", "cv", "test"), "A"),
    ("E1", "cf-V-ft", "cf-MLP-jac", ("dev", "cv", "test"), "effect"),
    ("E2", "IDM-veh", "IDM-type", ("dev", "cv", "test"), "effect"),
]


def run_paired(bundles: dict, events: pd.DataFrame, n_boot: int) -> dict:
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    res = {}
    for cid, a, b, splits, _ in COMPARISONS:
        for sp in splits:
            ba, bb = bundles.get(a), bundles.get(b)
            if ba is None or bb is None:
                res[(cid, sp)] = None
                continue
            ev, da, db = {"dev": (dev, ba.full, bb.full), "cv": (dev, ba.cv, bb.cv), "test": (test, ba.full, bb.full)}[sp]
            res[(cid, sp)] = paired(ev, da.get("ens"), db.get("ens"), n_boot)
    return res


def g(res, cid, sp, grp="overall", key="spearman_diff"):
    r = res.get((cid, sp))
    return None if not r or grp not in r else r[grp][key]


def diff_md(res, cid, sp) -> str:
    r = res.get((cid, sp))
    if not r:
        return "unavailable (incomplete / non-finite predictions or missing fits)"
    o = r["overall"]
    per = "; ".join(f"{c} {r[c]['spearman_diff']:+.3f} [{r[c]['spearman_diff_lo']:+.3f},{r[c]['spearman_diff_hi']:+.3f}]"
                    for c in GROUPS[1:] if c in r)
    return (f"rho {o['spearman_diff']:+.3f} [{o['spearman_diff_lo']:+.3f},{o['spearman_diff_hi']:+.3f}], "
            f"MAE {o['mae_diff']:+.4f} [{o['mae_diff_lo']:+.4f},{o['mae_diff_hi']:+.4f}] (n={o['n_pairs']} pairs); per controller: {per}")


# ------------------------------------------------------------------ mechanical verdicts (pre-declared rules; STAGE11_PLAN)
def verdicts(res: dict) -> dict:
    def lo(c, s):
        return g(res, c, s, key="spearman_diff_lo")

    def hi(c, s):
        return g(res, c, s, key="spearman_diff_hi")

    def d(c, s):
        return g(res, c, s)
    out = {}
    # Track B
    need = [lo("B1", "cv"), lo("B2", "cv"), d("B1", "dev"), d("B2", "dev")]
    if any(x is None for x in need):
        out["B"] = "INCOMPLETE (a required paired comparison is unavailable)"
    else:
        sota = lo("B1", "cv") > 0 and lo("B2", "cv") > 0 and d("B1", "dev") >= 0 and d("B2", "dev") >= 0
        contains0 = {s: (lo("B1", s) is not None and lo("B1", s) <= 0 <= hi("B1", s)) for s in ("dev", "cv", "test")}
        # "either split": CV-dev or test (dev-ens is the in-sample selection split, reported but not used for the tie)
        tie = contains0["cv"] or contains0["test"]
        out["B_detail"] = {"V-ft-cfVft_CV_lo>0": lo("B1", "cv") > 0, "V-ft-IDMveh_CV_lo>0": lo("B2", "cv") > 0,
                           "V-ft-cfVft_dev>=0": d("B1", "dev") >= 0, "V-ft-IDMveh_dev>=0": d("B2", "dev") >= 0,
                           "V-ft-cfVft_CI_contains_0": contains0}
        if tie:                                   # the tie rule overrides: a CI containing 0 on either split blocks the claim
            out["B"] = 'NO SOTA CLAIM; TIE: "vehicle conditioning is what matters"' + \
                       f" (V-ft - cf-V-ft CI contains 0 on {[s for s, v in contains0.items() if v and s != 'dev']})"
        elif sota:
            out["B"] = "CLAIM: V-ft SOTA (vehicle-aware)"
        else:
            out["B"] = "NO SOTA CLAIM (rule not met, no tie either)"
    # Track A
    comp = {}
    for cid, name in (("A1", "cf-stability (supplied, test only)"), ("A2", "cf-MLP-jac"), ("A3", "IDM-type")):
        t = lo(cid, "test")
        c = lo(cid, "cv")
        comp[name] = {"test_lo": t, "cv_lo": c,
                      "claim": (t is not None and t > 0) if cid == "A1" else (t is not None and c is not None and t > 0 and c > 0)}
    out["A_detail"] = comp
    if any(v["test_lo"] is None for v in comp.values()):
        out["A"] = "INCOMPLETE (a required paired comparison is unavailable)"
    else:
        out["A"] = ("CLAIM: U-roll SOTA (Track A)" if all(v["claim"] for v in comp.values()) else
                    "NO SOTA CLAIM (CI lo > 0 on CV-dev and test not met against every comparator)")
    return out


# ------------------------------------------------------------------ report
def build_report(bundles, mets, res, notes, n_boot) -> str:
    L = ["# STAGE 11 REPORT: same-information benchmark tracks", "",
         "AstaZero only; frozen events_v4 / splits; canonical stage-0 numpy replay + scoring; 5 seeds (IDM: one deterministic fit); "
         f"strict paired event bootstrap (n_boot={n_boot}). Plan: STAGE11_PLAN.md (pre-declared 2026-12-01). Test is reported, never "
         "used to decide. Dev ens = seed-mean ensemble on the 150 dev pairs (in-sample for the acceleration objective); CV-dev = "
         "leave-one-run-out ensemble (stage-4 folds); collisions = non-positive-gap replays summed over seeds (dev+test; CV column: CV-dev "
         "over seeds). gap / speed RMSE = mean over scored pairs of the replay trajectory RMSE vs the recording (seed-mean for ensembles). "
         "E2 = mean within-(type x vehicle) Spearman. `*` none.", ""]
    v = verdicts(res)
    L += ["## Verdicts (mechanical, pre-declared rules)", "", f"- **Track B**: {v['B']}", f"- **Track A**: {v['A']}", ""]
    if "B_detail" in v:
        L += [f"  - Track B detail: `{json.dumps(v['B_detail'])}`"]
    if "A_detail" in v:
        L += [f"  - Track A detail (CI lo of U-roll - comparator): `{json.dumps(v['A_detail'])}`"]
    L += ["", "Rules: Track B claim 'V-ft SOTA (vehicle-aware)' iff V-ft - cf-V-ft AND V-ft - IDM-veh both have CV-dev pooled diff CI lo > 0 "
              "and dev-ens diff >= 0; if V-ft - cf-V-ft CI contains 0 (read as: on CV-dev or on test) -> tie, 'vehicle conditioning is what "
              "matters'. Track A: no SOTA claim unless CI lo > 0 on CV-dev and test (cf-stability has test predictions only, so its "
              "criterion is test lo > 0).", ""]
    for track, names in (("A (controller-type information only)", TRACK_A), ("B (vehicle-aware)", TRACK_B)):
        L += [f"## Track {track}", ""]
        for tag, title in (("dev", "Dev ensemble (150 pairs)"), ("cv", "CV-dev (leave-one-run-out ensemble)"), ("test", "Test (84 pairs)")):
            L += [f"### {title}", "", HEAD] + [row_md(mets[n], tag) for n in names if n in mets] + [""]
    L += ["## Paired differences (a - b; 95% CI; pooled + per controller)", ""]
    for cid, a, b, splits, grp in COMPARISONS:
        L += [f"### {cid}: {a} - {b}  ({'Track ' + grp if grp != 'effect' else 'vehicle-conditioning effect'})", ""]
        for sp in splits:
            L += [f"- {dict(dev='dev ens', cv='CV-dev', test='test')[sp]}: {diff_md(res, cid, sp)}"]
        L += [""]
    if notes:
        L += ["## Notes / deviations", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out = Path(a.out)
    from phantomjam.stage4 import folds as F
    _, events, _ = F.load_inputs()
    bundles = load_all(out, events)
    mets = {n: metrics(b, events) for n, b in bundles.items()}
    res = run_paired(bundles, events, a.n_boot)
    notes = json.loads((out / "evaluate_notes.json").read_text()) if (out / "evaluate_notes.json").exists() else []
    notes += [f"{n}: seeds full={len(b.seeds())} cv={len(b.seeds(True))}" for n, b in bundles.items()]
    for p in sorted((out / "runs" / "IDM-type").glob("*/fit.json")) + sorted((out / "runs" / "IDM-veh").glob("*/fit.json")):
        j = json.loads(p.read_text())
        if any(j["at_bound"]) or not j["converged"]:
            notes.append(f"IDM fit {p.parent.parent.name}/{p.parent.name}: converged={j['converged']} at_bound={dict(zip(j['parameter_names'], j['at_bound']))} "
                         f"train speed RMSE {j['train_speed_rmse']:.3f}")
    (out / "STAGE11_REPORT.md").write_text(build_report(bundles, mets, res, notes, a.n_boot), encoding="utf-8")
    (out / "paired_diffs.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, indent=1, default=float), encoding="utf-8")
    print("wrote", out / "STAGE11_REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

