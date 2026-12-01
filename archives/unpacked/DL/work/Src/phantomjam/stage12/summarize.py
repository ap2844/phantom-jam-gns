"""python -m phantomjam.stage12.summarize [--out Results/stage12] [--n-boot 1000] [--smoke] -> STAGE12_SUMMARY.md (<= 120 lines, mechanical verdicts).

Test is reported, never used for a decision. E1 rule: the V-ft lead SURVIVES iff paired(causal V-ft - causal U-roll) on CV-dev (pooled, 5-seed
ensemble) has Spearman-diff CI lo > 0. E2: predictions P1-P4 of STAGE12_PLAN.md. E3: stage-10 I5 noise table / D1 / D3 rules on the monotone arch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import comparators as cm
from phantomjam.stage1.evaluate import _norm
from phantomjam.stage10 import summarize as S
from phantomjam.stage10.sweep import ROOTS, load_config
from phantomjam.stage12 import synth as SY

WORK = Path(__file__).resolve().parents[3]
MAX_LINES = 120


def e2_section(out: Path) -> list:
    d = out / "E2"
    L = ["", "## E2 synthetic known-answer noise experiment (law f_dv=.6, f_v=-.3; margin m = +.12 stable / -.005 near-boundary / -.04 unstable)"]
    if not (d / "linear.csv").exists():
        return L + ["E2 missing (step failed or not run)"]
    v = SY.verdicts(d)
    lv, mv = v["linear"], v.get("mlp")
    L.append(f"Predictions (linear LS | MLP): P1 corrected flips unstable->stable & shifts margin up: {lv['P1']} | {mv['P1'] if mv else 'n/a'};  "
             f"P2 sham ~ plain: {lv['P2']} | {mv['P2'] if mv else 'n/a'};  P3 analytic identity: {v['P3']} (max err {v['P3_max_err']:.1e});  "
             f"P4 stable regime stays stable: {lv['P4']} | {mv['P4'] if mv else 'n/a'}")
    dd = lv["detail"]
    L.append("Mean margin shift vs plain at eta=5% (linear): " + "; ".join(
        f"{r}: corr {dd[f'shift_corr_minus_plain[{r}]']:+.3f}, sham {dd[f'shift_sham_minus_plain[{r}]']:+.4f}" for r in SY.REGIMES if f"shift_corr_minus_plain[{r}]" in dd))
    for name, f in (("linear LS", "linear.csv"), ("tanh MLP 3-32-32-1", "mlp.csv")):
        if not (d / f).exists():
            continue
        df = pd.read_csv(d / f)
        t = SY.summary_table(df)
        L += [f"{name} ({df.rep.nunique()} datasets/seeds per cell; wrong-sign = false-stable if truly unstable, false-unstable if truly stable; amp = 4-follower dip ratio, truth in last col):",
              "| regime | eta | arm | m-hat mean (true) | wrong-sign | f_s / f_dv / f_v | amp-hat med / true |", "|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            if r.arm != "clean" and r.eta != 0.05 and r.arm not in ("plain", "corrected"):
                continue
            tm = df[df.regime == r.regime].m_true.iloc[0]
            ws = r.false_stable if np.isfinite(r.false_stable) else r.false_unstable
            L.append(f"| {r.regime} | {r.eta:g} | {r.arm} | {r.m_hat_mean:+.3f} ({tm:+.3f}) | {ws:.2f} | {r.f_s:.3f}/{r.f_dv:.3f}/{r.f_v:.3f} | {r.amp_hat_med:.2f} / {r.amp_true:.2f} |")
    return L


def e3_section(out: Path, events, n_boot: int, smoke: bool) -> list:
    cfg = load_config(WORK / "Configs" / "stage12" / ("e3_smoke.toml" if smoke else "e3.toml"))
    L = S.noise_section(out, cfg, events, n_boot)
    if len(L) > 1:
        L[1] = "## E3 noise audit, MONOTONE arch (stage-10 I5 protocol: eta=5% SD v, 100 fixed epochs; arms x checkpoint; mean over seeds x types)"
    p0, p1 = WORK / "Results" / "stage10" / "I5" / "margins.csv", out / "I5" / "margins.csv"
    if p0.exists() and p1.exists():
        a, b = pd.read_csv(p0), pd.read_csv(p1)
        L += ["Comparison with stage-10 I5 (unconstrained U-roll arch): stable share / mean f_v / mean margin, unconstrained -> monotone (sel checkpoint)",
              "| arm | stable share | f_v | margin |", "|---|---|---|---|"]
        for arm in ("N-clean", "N-plain", "N-corr", "N-sham", "N-part50"):
            x, y = (z[(z.model == arm) & (z.ckpt == "sel") & np.isfinite(z.margin)] for z in (a, b))
            if len(x) and len(y):
                L.append(f"| {arm} | {(x.margin >= 0).mean():.3f} -> {(y.margin >= 0).mean():.3f} | {x.f_v.mean():+.3f} -> {y.f_v.mean():+.3f} | "
                         f"{x.margin.mean():+.4f} -> {y.margin.mean():+.4f} |")
    return L


def e1_section(out: Path, events, n_boot: int) -> list:
    L = ["", "## E1 causal-target check (one-sided SG, same span/order; labels, splits, folds, replay inputs frozen)"]
    cdir = out / "_cache"
    for f in cdir.glob("*.info.json"):
        i = json.loads(f.read_text(encoding="utf-8"))
        L.append(f"causal vs centred target: mean |diff| {i['mean_abs_diff_causal_vs_centred']:.4f}, corr {i['corr_causal_centred']:.4f}; "
                 f"centred self-check max diff {i['centred_selfcheck_max_abs_diff']:.1e}; rows in expanding window {i['rows_in_expanding_window']}")
    ids = {"cu": ("C-U-roll", out / "E1" / "predictions", out / "E1" / "cv" / "predictions"),
           "cv": ("C-V-ft", out / "E1" / "predictions", out / "E1" / "cv" / "predictions"),
           "ou": ("U-roll", WORK / "Results" / "stage1" / "predictions", WORK / "Results" / "stage4" / "cv" / "predictions"),
           "ov": ("V-ft", WORK / "Results" / "stage6" / "predictions", WORK / "Results" / "stage6" / "cv" / "predictions")}
    B = {k: S.load_bundle(n, p, c, n) for k, (n, p, c) in ids.items()}
    dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
    dt = events[events.split.isin(["train", "val", "test"])]
    if not B["cv"].full:
        return L + ["E1 predictions missing (steps failed or not run)"]
    L += ["| model (seeds/cv seeds) | dev rho all/h/min/max | CV-dev rho | test rho | MAE dev/cv/test | coll (dev+test, seed-sum) |", "|---|---|---|---|---|---|"]
    for k, nm in (("cu", "causal U-roll"), ("cv", "causal V-ft"), ("ou", "centred U-roll"), ("ov", "centred V-ft")):
        b = B[k]
        sc = {t: S.score(d.get("ens"), ev) for t, ev, d in (("dev", dev, b.full), ("cv", dev, b.cv), ("test", test, b.full))}
        mae = "/".join(S.f3(sc[t]["overall"][1]) if sc[t] else "n/a" for t in ("dev", "cv", "test"))
        L.append(f"| {nm} ({len(b.seeds())}/{len(b.seeds(True))}) | {S.cell(sc['dev'])} | {S.cell(sc['cv'])} | {S.cell(sc['test'])} | {mae} | {S.collisions(b, dt)} |")
    try:
        cf, _ = cm.load_cf_baseline(test)
        cf = _norm(cf) if cf is not None else None
    except Exception:  # noqa: BLE001
        cf = None
    L += ["Paired differences (Spearman diff, 95% event bootstrap CI; decisive = first row, CV-dev column):","| comparison | dev | CV-dev | test | MAE diff CV-dev |", "|---|---|---|---|---|"]

    def pc(a, b, which):
        d = {"dev": (dev, a.full, b.full), "cv": (dev, a.cv, b.cv), "test": (test, a.full, b.full)}[which]
        return S.paired(d[0], d[1].get("ens"), d[2].get("ens"), n_boot)
    res = {}
    comps = [("causal V-ft - causal U-roll", B["cv"], B["cu"]), ("centred V-ft - centred U-roll", B["ov"], B["ou"]),
             ("causal V-ft - centred V-ft", B["cv"], B["ov"]), ("causal U-roll - centred U-roll", B["cu"], B["ou"])]
    for nm, a, b in comps:
        g = {w: pc(a, b, w) for w in ("dev", "cv", "test")}
        res[nm] = g
        mae = f"{g['cv']['overall']['mae_diff']:+.4f}" if g["cv"] else "n/a"
        L.append(f"| {nm} | {S.ci(g['dev'])} | {S.ci(g['cv'])} | {S.ci(g['test'])} | {mae} |")
    if cf is not None and B["cv"].full.get("ens") is not None:
        g = S.paired(test, B["cv"].full["ens"], cf, n_boot)
        gm = S.paired(test, B["ov"].full.get("ens"), cf, n_boot)
        L.append(f"causal V-ft - verified cf (test, reported only): {S.ci(g)}, MAE diff {g['overall']['mae_diff'] if g else float('nan'):+.4f}; "
                 f"centred V-ft - cf: {S.ci(gm)}")
    else:
        L.append("cf comparison: unavailable")
    g = res["causal V-ft - causal U-roll"]["cv"]
    if g is None:
        L.append("E1 VERDICT: INCOMPLETE (CV-dev paired comparison unavailable)")
    else:
        lo = g["overall"]["spearman_diff_lo"]
        L.append(f"E1 VERDICT: V-ft lead {'SURVIVES' if lo > 0 else 'DOES NOT SURVIVE'} the causal filter (CV-dev pooled paired CI lo = {lo:+.3f}; rule: lo > 0)")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "Results" / "stage12"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    from phantomjam.stage4 import folds as F
    _, events, _ = F.load_inputs()
    status = json.loads((out / "stage12_status.json").read_text(encoding="utf-8")) if (out / "stage12_status.json").exists() else {}
    bad = [f"{i}.{s}" for i, d in status.items() for s, r in d.items() if r.get("status") == "FAILED"]
    L = ["# STAGE 12 SUMMARY (auto-generated; test reported, never used for decisions; rules in DL/STAGE12_PLAN.md)", "",
         f"Steps ok: {sum(1 for d in status.values() for r in d.values() if r.get('status') in ('ok', 'skipped-done'))}; FAILED: {', '.join(bad) or 'none'}"
         + ("  [SMOKE RUN: tiny settings, numbers meaningless]" if a.smoke else "")]
    for fn in (lambda: e2_section(out), lambda: e3_section(out, events, a.n_boot, a.smoke), lambda: e1_section(out, events, a.n_boot)):
        try:
            L += fn()
        except Exception as exc:  # noqa: BLE001  one broken section must not hide the others
            L += ["", f"SECTION ERROR: {type(exc).__name__}: {exc}"]
    if len(L) > MAX_LINES:
        L = L[:MAX_LINES - 1] + [f"... truncated ({len(L) - MAX_LINES + 1} lines)"]
    (out / "STAGE12_SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'STAGE12_SUMMARY.md'} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
