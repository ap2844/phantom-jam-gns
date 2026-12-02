"""python -m phantomjam.stage10.summarize [--config ...] [--out Results/stage10] [--n-boot 1000] [--summary-name OVERNIGHT_SUMMARY.md]

Builds <out>/OVERNIGHT_SUMMARY.md (<= 150 lines) from the evaluate-step outputs. Runs with whatever exists: missing items /
seeds / CV are marked, never fatal. Reference = V-ft (Results/stage6 predictions, full-data + CV-dev). Decision rule (OVERNIGHT_PLAN,
applied mechanically; test is reported, never used): ADVANCE iff dev-ensemble pooled Spearman >= ref + .01 AND paired CI lo > -.01
AND (CV exists) CV-dev ACC-min Spearman diff >= 0 AND dev (and CV) MAE not worse by > .002 AND collisions (seeds x dev+test) <= ref.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import compare as cp
from phantomjam.stage1.evaluate import ensemble
from phantomjam.stage10 import evalcore as E
from phantomjam.stage10.evaluate import pred_path
from phantomjam.stage10.sweep import DEFAULT_CONFIG, ROOTS, load_config
from phantomjam.stage6.common import mean_within_spearman, vehicle_table

KEY = E.KEY
GROUPS = ("overall", "human", "ACC-min", "ACC-max")
MAX_LINES = 150


# ------------------------------------------------------------------ bundles
class Bundle:
    def __init__(self, name, full: dict, cv: dict):
        self.name, self.full, self.cv = name, full, cv      # {seed|'ens': frame}

    def seeds(self, cv=False):
        d = self.cv if cv else self.full
        return sorted(k for k in d if k != "ens")


def load_bundle(name, pdir: Path, cdir: Path, stem: str, seeds=range(5)) -> Bundle:
    def rd(d):
        o = {}
        for s in list(seeds) + ["ens"]:
            p = E.read_pred(Path(d) / (f"{stem}_" + ("ensemble" if s == "ens" else f"seed{s}") + ".csv"))
            if p is not None:
                o[s] = p
        return o
    return Bundle(name, rd(pdir), rd(cdir))


def pair_bundle(name, a: Bundle, b: Bundle) -> Bundle:
    """Seed-wise mean of two bundles (A4)."""
    def mix(da, db):
        o = {s: ensemble([da[s], db[s]]) for s in da if s != "ens" and s in db}
        if o:
            o["ens"] = ensemble(list(o.values()))
        return o
    return Bundle(name, mix(a.full, b.full), mix(a.cv, b.cv))


# ------------------------------------------------------------------ scoring
def req(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[ev.scored.astype(bool) & ev.D.notna()]


def score(pred, ev) -> dict | None:
    if pred is None:
        return None
    m = req(ev).merge(pred[KEY + ["D_hat"]], on=KEY, how="left")
    out = {"nfail": int((~np.isfinite(m.D_hat.to_numpy(float))).sum())}
    for g in GROUPS:
        x = m if g == "overall" else m[m.controller_type.astype(str) == g]
        out[g] = (E.sp(x.D_hat, x.D), float(np.nanmean(np.abs(x.D_hat.to_numpy(float) - x.D.to_numpy(float)))) if len(x) else np.nan)
    return out


def collisions(b: Bundle, ev_all, seeds=None) -> int | None:
    seeds = [s for s in b.seeds() if seeds is None or s in seeds]
    if not seeds:
        return None
    r = req(ev_all)[KEY]
    return int(sum(b.full[s].merge(r, on=KEY)["non_positive_gap"].astype(bool).sum() for s in seeds))


def paired(ev, a, b, n_boot):
    if a is None or b is None:
        return None
    try:
        r = req(ev)[KEY]
        res = cp.paired_bootstrap(ev, a.merge(r, on=KEY, how="inner"), b.merge(r, on=KEY, how="inner"), "a", "b", n_boot=n_boot)
        return res["groups"]
    except Exception:           # PairedKeyError (incomplete / non-finite) -> unavailable, never silently filled
        return None


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}"


def cell(sc, what=0):
    if sc is None:
        return "n/a"
    s = "/".join(f3(sc[g][what]) for g in GROUPS)
    return s + ("*" if sc["nfail"] else "")


def ci(g, key="spearman_diff"):
    if not g:
        return "n/a"
    r = g["overall"]
    return f"{r[key]:+.3f}[{r[key + '_lo']:+.3f},{r[key + '_hi']:+.3f}]"


# ------------------------------------------------------------------ one variant versus the reference
def evaluate_variant(b: Bundle, ref: Bundle, events, n_boot, wcache) -> dict:
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    dt = events[events.split.isin(["train", "val", "test"])]
    r = {"name": b.name, "seeds": len(b.seeds()), "cv_seeds": len(b.seeds(True))}
    for tag, ev, d in (("dev", dev, b.full), ("test", test, b.full), ("cv", dev, b.cv)):
        r[tag] = score(d.get("ens"), ev)
    r["coll"] = collisions(b, dt)
    r["coll_ref"] = collisions(ref, dt, b.seeds())      # same seeds as the variant
    r["p_dev"] = paired(dev, b.full.get("ens"), ref.full.get("ens"), n_boot) if b is not ref else None
    r["p_test"] = paired(test, b.full.get("ens"), ref.full.get("ens"), n_boot) if b is not ref else None
    r["p_cv"] = paired(dev, b.cv.get("ens"), ref.cv.get("ens"), n_boot) if b is not ref else None
    r["e2"] = []
    for tag, ev, d in (("dev", dev, b.full), ("cv", dev, b.cv), ("test", test, b.full)):
        p = d.get("ens")
        if p is None:
            r["e2"].append(np.nan)
            continue
        vt = vehicle_table(p, ev, b.name)
        r["e2"].append(float(mean_within_spearman(vt).iloc[-1, -1]) if len(vt) else np.nan)
    return r


def plan_rule(r) -> str:
    if r["p_dev"] is None:
        return "INCOMPLETE(dev)"
    g = r["p_dev"]["overall"]
    fails = []
    if not g["spearman_diff"] >= 0.01:
        fails.append("dev<+.01")
    if not g["spearman_diff_lo"] > -0.01:
        fails.append("CIlo")
    if not g["mae_diff"] <= 0.002:
        fails.append("MAE")
    if r["p_cv"] is not None:
        if not r["p_cv"]["ACC-min"]["spearman_diff"] >= 0:
            fails.append("CV-min")
        if not r["p_cv"]["overall"]["mae_diff"] <= 0.002:
            fails.append("CV-MAE")
    if r["coll"] is None or r["coll_ref"] is None:
        fails.append("coll?")
    elif r["coll"] > r["coll_ref"]:
        fails.append("coll")
    return "ADVANCE" if not fails else "no:" + ",".join(fails)


def hyp_rule(rule, r, ref_r, all_r) -> str:
    """Hypothesis-specific pre-declared rule from AUDIT_PROMPT section 5 (reported next to the plan rule)."""
    try:
        d = r["p_dev"]["overall"]["spearman_diff"] if r["p_dev"] else np.nan
        if rule == "A3":
            c = r["p_cv"]
            ok = c is not None and c["overall"]["spearman_diff"] >= 0.01 and c["ACC-min"]["spearman_diff"] >= -0.01
            return "A3:" + ("PASS" if ok else "fail" if c is not None else "no-CV")
        if rule == "B2":
            return "B2:" + ("PASS" if r["coll"] is not None and r["coll"] < r["coll_ref"] and d >= -0.005 else "fail")
        if rule == "B1":
            return "B1:" + ("PASS(|d|<=.01)" if abs(d) <= 0.01 else "fail")
        if rule == "A2":
            lead = next((x for x in all_r if x["name"] == "V-ft-leader"), None)
            ok = lead is not None and lead["p_dev"] is not None and lead["p_dev"]["overall"]["spearman_diff"] < 0.01 and \
                lead["p_dev"]["overall"]["spearman_diff"] <= 0.0
            return "A2:" + ("leader gain<=0 (consistent)" if ok else "see dev diffs")
    except Exception as exc:  # noqa: BLE001
        return f"{rule}:err({type(exc).__name__})"
    return ""


def row_for(r, rule, ref_r, all_r) -> str:
    mae = "/".join(f3(r[t]["overall"][1]) if r[t] else "n/a" for t in ("dev", "cv", "test"))
    pd_ = ci(r["p_dev"]) if r["p_dev"] else ("ref" if r is ref_r else "n/a")
    pc = ci(r["p_cv"]) if r["p_cv"] else ("ref" if r is ref_r else "n/a")
    pcm = (f"{r['p_cv']['ACC-min']['spearman_diff']:+.3f}" if r["p_cv"] else "n/a")
    pt = ci(r["p_test"]) if r["p_test"] else ("ref" if r is ref_r else "n/a")
    e2 = "/".join(f3(x) for x in r["e2"])
    verdict = "(reference)" if r is ref_r else f"{plan_rule(r)} {hyp_rule(rule, r, ref_r, all_r)}".strip()
    coll = f"{r['coll']}" if r["coll"] is not None else "n/a"
    return (f"| {r['name']} ({r['seeds']}s/{r['cv_seeds']}cv) | {cell(r['dev'])} | {cell(r['cv'])} | {cell(r['test'])} | {mae} | "
            f"{coll} | {pd_} | {pc} (min {pcm}) | {pt} | {e2} | {verdict} |")


TABLE_HEAD = ("| variant | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll | d dev [CI] | d CV [CI] | d test [CI] "
              "| E2 within dev/cv/test | verdict |\n|" + "---|" * 11)


# ------------------------------------------------------------------ extra analyses
def pav(x, y):
    """Isotonic (non-decreasing) regression fit; returns predict(x_new)."""
    o = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    blocks = []
    for xi, yi in zip(xs, ys):
        blocks.append([yi, 1.0, xi, xi])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b2, b1 = blocks.pop(), blocks.pop()
            w = b1[1] + b2[1]
            blocks.append([(b1[0] * b1[1] + b2[0] * b2[1]) / w, w, b1[2], b2[3]])
    bx = np.array([0.5 * (b[2] + b[3]) for b in blocks])
    by = np.array([b[0] for b in blocks])
    return lambda xn: np.interp(np.asarray(xn, float), bx, by)


def calibration_table(ref: Bundle, events) -> list:
    """A5: per-follower-vehicle isotonic map D_hat -> D fit on CV-dev only. Honest CV-dev numbers via leave-one-run-out
    calibration; test = map fit on all CV-dev applied to the full-data ensemble."""
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    cvp, fp = ref.cv.get("ens"), ref.full.get("ens")
    if cvp is None or fp is None:
        return ["| A5 | n/a (reference CV-dev or full ensemble missing) |"]
    m = req(dev).merge(cvp[KEY + ["D_hat"]], on=KEY)
    m = m[np.isfinite(m.D_hat)]
    cal = m.D_hat.to_numpy(float).copy()
    for run in m.run_id.unique():
        te = (m.run_id == run).to_numpy()
        for v in m.follower_vehicle.unique():
            vm = (m.follower_vehicle == v).to_numpy()
            tr = vm & ~te
            if tr.sum() >= 5 and (vm & te).any():
                cal[vm & te] = pav(m.D_hat[tr], m.D[tr])(m.D_hat[vm & te])
    t = req(test).merge(fp[KEY + ["D_hat"]], on=KEY)
    t = t[np.isfinite(t.D_hat)]
    tc = t.D_hat.to_numpy(float).copy()
    for v in t.follower_vehicle.unique():
        vm_tr, vm_te = (m.follower_vehicle == v).to_numpy(), (t.follower_vehicle == v).to_numpy()
        if vm_tr.sum() >= 5:
            tc[vm_te] = pav(m.D_hat[vm_tr], m.D[vm_tr])(t.D_hat[vm_te])
    rows = []
    for tag, d, c_, df in (("CV-dev (LORO-calibrated)", m.D, cal, m), ("test (map from CV-dev)", t.D, tc, t)):
        s0, s1 = E.sp(df.D_hat, d), E.sp(c_, d)
        m0, m1 = np.mean(np.abs(df.D_hat - d)), np.mean(np.abs(c_ - d))
        rows.append(f"| {tag} | {s0:.3f} -> {s1:.3f} | {m0:.4f} -> {m1:.4f} | "
                    f"{'PASS' if (m1 < m0 and s1 >= s0 - 0.01) else 'fail'} (MAE down, rho not worse by >.01) |")
    return rows


# ------------------------------------------------------------------ noise audit
def noise_section(out: Path, cfg, events, n_boot) -> list:
    it = next((i for i in cfg["items"] if i["id"] == "I5"), None)
    if it is None:
        return []
    L = ["", "## I5 D1/D3 noise audit (U-roll arch, eta=5% SD v, 100 fixed epochs; arms x checkpoint; mean over seeds x types)"]
    mpath = out / "I5" / "margins.csv"
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    dt = events[events.split.isin(["train", "val", "test"])]
    if not mpath.exists():
        return L + ["I5 margins missing (evaluate step failed or not run)."]
    mg = pd.read_csv(mpath)
    mg["stable"] = mg.margin >= 0
    d2p = out / "I5" / "d2_disagreement.csv"
    d2 = pd.read_csv(d2p) if d2p.exists() else pd.DataFrame()
    L += ["| arm | ckpt | seeds | stable share | false-stable | coll (seed-sum) | test rho ens | f_s | f_dv | f_v | margin | D2 disagree (margin vs D-hat) |",
          "|" + "---|" * 12]
    clean = mg[(mg.model == "N-clean")]
    per_seed_coll = {}
    for run in it["runs"]:
        for ck in cfg["runs"][run].get("ckpts", ["sel"]):
            sfx = "" if ck == "sel" else f"@{ck}"
            pr = {}
            for s in range(5):
                p = E.read_pred(pred_path(out, "I5", run, ck, s))
                if p is not None:
                    pr[s] = p
            rq = req(dt)[KEY]
            for s, p in pr.items():
                per_seed_coll[(run, ck, s)] = int(p.merge(rq, on=KEY)["non_positive_gap"].astype(bool).sum())
            ens = E.read_pred(pred_path(out, "I5", run, ck, "ens"))
            sc = score(ens, test)
            g = mg[(mg.model == run) & (mg.ckpt == ck)]
            if g.empty:
                L.append(f"| {run} | {ck} | 0 | n/a | n/a | n/a | {f3(sc['overall'][0]) if sc else 'n/a'} | | | | | |")
                continue
            ok = g[np.isfinite(g.margin)]
            cg = clean[clean.ckpt == ck][["seed", "controller", "vehicle", "bin", "stable"]].rename(columns={"stable": "cstable"})
            j = ok.merge(cg, on=["seed", "controller", "vehicle", "bin"], how="left")
            flip = float(np.mean(j.stable & (j.cstable == False))) if len(j) and j.cstable.notna().any() else np.nan  # noqa: E712
            dd = d2[(d2.model == run) & (d2.ckpt == ck)].disagree_margin_vs_Dhat.mean() if len(d2) else np.nan
            coll = sum(v for (r_, c_, s_), v in per_seed_coll.items() if r_ == run and c_ == ck)
            L.append(f"| {run} | {ck} | {g.seed.nunique()} | {ok.stable.mean():.3f} | {f3(flip)} | {coll} | "
                     f"{f3(sc['overall'][0]) if sc else 'n/a'} | {ok.f_s.mean():.3f} | {ok.f_dv.mean():.3f} | {ok.f_v.mean():.3f} | "
                     f"{ok.margin.mean():.4f} | {f3(dd)} |")
    # mechanism: corrected - sham in healthy runs (collisions <= clean + 2 on that seed)
    for ck in ("sel", "final"):
        cells = []
        for s in range(5):
            for c in ("human", "ACC-min", "ACC-max"):
                a = mg[(mg.model == "N-corr") & (mg.ckpt == ck) & (mg.seed == s) & (mg.controller == c)]
                b = mg[(mg.model == "N-sham") & (mg.ckpt == ck) & (mg.seed == s) & (mg.controller == c)]
                if a.empty or b.empty:
                    continue
                healthy = all(per_seed_coll.get((r_, ck, s), 10 ** 6) <= per_seed_coll.get(("N-clean", ck, s), -10 ** 6) + 2
                              for r_ in ("N-corr", "N-sham"))
                cells.append((healthy, np.nanmean(a.f_s.to_numpy() - b.f_s.to_numpy()), np.nanmean(a.f_v.to_numpy() - b.f_v.to_numpy()),
                              np.nanmean(a.margin.to_numpy() - b.margin.to_numpy())))
        h = [c for c in cells if c[0]]
        if not cells:
            L.append(f"D1 [{ck}]: no corrected/sham pairs available")
            continue
        k = sum(1 for c in h if c[1] > 0 and c[2] < 0)
        sup = len(h) >= 3 and np.mean([c[1] for c in h]) > 0 and np.mean([c[2] for c in h]) < 0 and k / len(h) >= 0.75
        fal = len(h) >= 3 and not sup
        L.append(f"D1 [{ck}]: corrected-sham, healthy cells {len(h)}/{len(cells)}: mean d f_s={np.mean([c[1] for c in h]) if h else np.nan:+.4f}, "
                 f"d f_v={np.mean([c[2] for c in h]) if h else np.nan:+.4f} (predicted +,-), both-signs {k}/{len(h)} -> "
                 f"{'SUPPORTED' if sup else 'FALSIFIED(healthy shift absent)' if fal else 'INCONCLUSIVE (<3 healthy cells)'}")
    # D3 partial
    for ck in ("sel", "final"):
        g = lambda run: mg[(mg.model == run) & (mg.ckpt == ck)].stable.mean()  # noqa: E731
        ok_c = all(per_seed_coll.get(("N-part50", ck, s), 10 ** 6) <= per_seed_coll.get(("N-clean", ck, s), -10 ** 6) + 2 for s in range(5))
        fs = g("N-part50") <= g("N-plain") + 0.1
        L.append(f"D3 [{ck}]: partial a=.5 collisions<=clean+2 on all seeds: {ok_c}; false-stable proxy (stable share) <= plain+.1: {fs} "
                 f"({g('N-part50'):.3f} vs {g('N-plain'):.3f}); Spearman-in-clean-spread: see test rho column")
    return L


# ------------------------------------------------------------------ analysis items
def ar1_section(out) -> list:
    p = out / "I6" / "ar1_summary.csv"
    L = ["", "## I6 C1 AR(1) replay of V-ft (draws per seed; stationary sigma, rho from dev residuals)"]
    if not p.exists():
        return L + ["missing"]
    d = pd.read_csv(p)
    L += ["| model | split | rho det | rho per-draw mean+-sd [min,max] | rho of mean D-hat | rho of median D-hat | MAE det -> mean D-hat | bias(mean-det) |", "|" + "---|" * 8]
    for _, r in d[d.model.isin(["ensemble", "seed0"])].iterrows():
        L.append(f"| {r.model} | {r.split} | {r.spearman_det:.3f} | {r.spearman_per_draw_mean:.3f}+-{r.spearman_per_draw_sd:.3f} "
                 f"[{r.spearman_per_draw_min:.3f},{r.spearman_per_draw_max:.3f}] | {r.spearman_mean_Dhat:.3f} | {r.spearman_median_Dhat:.3f} "
                 f"| {r.mae_det:.4f} -> {r.mae_mean_Dhat:.4f} | {r.bias_mean_minus_det:+.4f} |")
    e = d[(d.model == "ensemble") & (d.split == "dev")]
    if len(e):
        r = e.iloc[0]
        L.append(f"C1 verdict (dev ens): per-draw rho lower than deterministic: {r.spearman_per_draw_mean < r.spearman_det - 0.01}; "
                 f"mean D-hat biased upward: {r.bias_mean_minus_det > 0}")
    return L


def ceiling_section(out, ref: Bundle, events) -> list:
    p = out / "I7" / "ceiling.json"
    L = ["", "## I7 E1 D noise ceiling (OXTS-like 2 cm/s speed noise through the frozen R2 rule; dip-rule sensitivity R2 vs R0)"]
    if not p.exists():
        return L + ["missing"]
    c = json.loads(p.read_text(encoding="utf-8"))
    test = events[events.split == "test"]
    v = score(ref.full.get("ens"), test)
    L += [f"recompute |D_R2 - D| max {c['recompute_max_abs_diff']:.4f}; draws {c['n_draws']}; V-ft test rho {f3(v['overall'][0]) if v else 'n/a'}",
          "| set | n | test-retest rho | ceiling sqrt(rel) | rho(D, noisy D) mean [p05] | rho(D, D_R0) | ceiling via rule sens. |", "|" + "---|" * 7]
    for k, s in c["sets"].items():
        L.append(f"| {k} | {s['n']} | {s['test_retest_spearman_mean']:.3f} | {s['ceiling_sqrt_reliability']:.3f} | "
                 f"{s['spearman_D_vs_noisy_D_mean']:.3f} [{s['spearman_D_vs_noisy_D_p05']:.3f}] | {s['rule_sensitivity_spearman_D_vs_Dv3']:.3f} | "
                 f"{s['rule_sensitivity_ceiling']:.3f} |")
    for sg, s in c.get("extra", {}).items():
        L.append(f"sensitivity sigma={sg} m/s: test ceiling {s['test']['ceiling_sqrt_reliability']:.3f} (test-retest {s['test']['test_retest_spearman_mean']:.3f}), "
                 f"dev ceiling {s['dev']['ceiling_sqrt_reliability']:.3f}")
    if v:
        L.append(f"V-ft within .02 of the measurement-noise ceiling (test): {v['overall'][0] >= c['sets']['test']['ceiling_sqrt_reliability'] - 0.02}")
    return L


def margin_section(out) -> list:
    p = out / "I8" / "margins.csv"
    L = ["", "## I8 E3/D2 margin benchmarks (stable share = share of per-speed-bin equilibria with m >= 0; R4: ACC-min < ACC-max; R5: human > ACC)"]
    if not p.exists():
        return L + ["missing"]
    m = pd.read_csv(p)
    m = m[np.isfinite(m.margin)].assign(stable=lambda d: d.margin >= 0)
    L += ["| model | share h / min / max | mean margin h / min / max | R4 pass (seeds) | R5 pass (seeds) | human read unstable |", "|" + "---|" * 6]
    for mod, g in m.groupby("model", sort=False):
        sh = {c: g[g.controller == c].stable.mean() for c in ("human", "ACC-min", "ACC-max")}
        mm = {c: g[g.controller == c].margin.mean() for c in sh}
        r4 = r5 = n = 0
        for s, gs in g.groupby("seed"):
            x = {c: gs[gs.controller == c].stable.mean() for c in sh}
            acc = gs[gs.controller != "human"].stable.mean()
            if all(np.isfinite(list(x.values()))):
                n += 1
                r4 += x["ACC-min"] < x["ACC-max"]
                r5 += x["human"] > acc
        L.append(f"| {mod} | {f3(sh['human'])}/{f3(sh['ACC-min'])}/{f3(sh['ACC-max'])} | {mm['human']:+.3f}/{mm['ACC-min']:+.3f}/{mm['ACC-max']:+.3f} "
                 f"| {r4}/{n} | {r5}/{n} | {f3(1 - sh['human'])} |")
    return L


def position_line(out) -> str:
    p = out / "I3" / "position_check.json"
    if not p.exists():
        return "position check: missing"
    c = json.loads(p.read_text(encoding="utf-8"))
    return (f"position check: {c['n_runs']} runs, {c['n_distinct_orders']} distinct platoon orders, positions per vehicle "
            f"{c['positions_per_vehicle']}, follower x position testable = {c['vehicle_position_independent_testable']}")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(ROOTS["stage10"]))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--summary-name", default="OVERNIGHT_SUMMARY.md")
    ap.add_argument("--ref-dir", default=str(ROOTS["stage6"]))
    a = ap.parse_args(argv)
    out, ref_dir = Path(a.out), Path(a.ref_dir)
    cfg = load_config(a.config)
    from phantomjam.stage4 import folds as F
    _, events, _ = F.load_inputs()
    status = json.loads((out / "queue_status.json").read_text(encoding="utf-8")) if (out / "queue_status.json").exists() else {}
    L = ["# OVERNIGHT SUMMARY (auto-generated; test reported, never used for decisions)", ""]
    L.append("Rule: ADVANCE iff dev-ens pooled rho >= V-ft+.01, paired CI lo > -.01, CV-dev ACC-min diff >= 0, MAE (dev, CV) not worse by > .002, "
             "collisions (seeds x dev+test) <= V-ft. rho cells = all/human/ACC-min/ACC-max, '*' = failed replays; coll = non-positive-gap trajectories.")
    bad = [f"{i}.{s}" for i, d in status.items() for s, r in d.items() if r.get("status") == "FAILED"]
    L.append(f"Queue: {sum(1 for d in status.values() for r in d.values() if r.get('status') in ('ok', 'skipped-done'))} steps ok; "
             f"FAILED steps: {', '.join(bad) if bad else 'none'}; items not started: "
             f"{', '.join(i['id'] for i in cfg['items'] if i['id'] not in status) or 'none'}")
    ref = load_bundle("V-ft", ref_dir / "predictions", ref_dir / "cv" / "predictions", "V-ft")
    if not ref.full:
        L.append(f"WARNING: reference V-ft predictions missing in {ref_dir}")
    wcache: dict = {}
    ref_r = evaluate_variant(ref, ref, events, a.n_boot, wcache)
    all_r: list = []
    for it in cfg["items"]:
        if it.get("kind", "fits") != "fits":
            continue
        iid = it["id"]
        L += ["", f"## {iid} {it['hyp']}: {it['title']}" + ("" if all(s.get("status") in ("ok", "skipped-done") for s in status.get(iid, {}).values())
                                                              and status.get(iid) else "  [NOT COMPLETE: " + ",".join(
                                                                  f"{k}={v.get('status')}" for k, v in status.get(iid, {}).items()) + "]")]
        notes = []
        npath = out / iid / "notes.json"
        if npath.exists():
            notes = json.loads(npath.read_text(encoding="utf-8"))
        L += [TABLE_HEAD]
        rs = []
        for rid in it["runs"]:
            for ck in cfg["runs"][rid].get("ckpts", ["sel"]):
                if iid == "I5":
                    continue              # arms are summarised in the dedicated noise table
                stem = rid + ("" if ck == "sel" else f"@{ck}")
                b = load_bundle(stem, out / iid / "predictions", out / iid / "cv" / "predictions", stem)
                rs.append((rid, b))
        if iid == "I5":
            L.pop()
            L.append("(arms: see noise table below)")
            rs = []
        res = [ref_r] if rs else []
        for rid, b in rs:
            if not b.full:
                L.append(f"| {rid} | MISSING (no predictions) |")
                continue
            res.append(evaluate_variant(b, ref, events, a.n_boot, wcache))
        all_r += res
        for r in res:
            L.append(row_for(r, it.get("rule", ""), ref_r, res))
        if notes:
            L.append(f"notes: {len(notes)} (first: {notes[0][:110]}) -> {out / iid / 'notes.json'}")
        if iid == "I3":
            L.append(position_line(out))
    L += noise_section(out, cfg, events, a.n_boot)
    L += ar1_section(out)
    L += ceiling_section(out, ref, events)
    L += margin_section(out)
    # A4 / A5 / E2
    L += ["", "## A4 ensemble V-ft + V-emb (seed-wise mean), A5 per-vehicle isotonic calibration (fit on CV-dev only), E2 within-cell rho"]
    emb = load_bundle("V-emb", ref_dir / "predictions", ref_dir / "cv" / "predictions", "V-emb")
    if emb.full and ref.full:
        a4 = evaluate_variant(pair_bundle("A4 V-ft+V-emb", ref, emb), ref, events, a.n_boot, wcache)
        em = evaluate_variant(emb, ref, events, a.n_boot, wcache)
        L += [TABLE_HEAD, row_for(ref_r, "", ref_r, []), row_for(em, "", ref_r, []), row_for(a4, "", ref_r, [])]
    else:
        L.append("A4: V-emb or V-ft predictions missing")
    L += ["| A5 split | rho before -> after | MAE before -> after | verdict |", "|---|---|---|---|"]
    L += calibration_table(ref, events)
    L.append("E2: last-but-one cell group of every table above = mean within-(type x vehicle) Spearman (dev/cv/test), see E2 column.")
    if len(L) > MAX_LINES:
        L = L[:MAX_LINES - 1] + [f"... truncated ({len(L) - MAX_LINES + 1} lines)"]
    (out / a.summary_name).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / a.summary_name} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())



