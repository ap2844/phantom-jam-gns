"""Amended analysis (3): dip rule A9 and new datasets A10, Docs/prereg_amendment_3.md.

Events, windows, merging, exclusions and the openACC splits are amendment 1's (phantomjam.events_v2);
t_arr', the cap and truncation are amendment 2's. A9 changes only how each follower's dip is measured
(phantomjam.dip_rules, rule "R2", plus the next-slowdown boundary of reading 3). A10 adds the new
datasets (Configs/campaigns_external.toml) with their own floors and a time-block split per run.
Everything sits behind flags in Configs/events_v4.toml: rule "R0", no boundary and the openACC floor
reproduce v3 exactly. v1, v2 and v3 outputs are never touched; v4 event ids are the v2 ids.

Usage:  python -m phantomjam.events_v4 --all          (or --campaign astazero --campaign uga_ev ...)
Outputs (git-ignored): Data/processed/<campaign>/events_v4.parquet (one row per event x pair),
event_list_v4.parquet, candidates_v4.parquet. Summaries: Results/events_v4/<campaign>/summary.*,
Results/events_v4/summary.md (all campaigns).
"""
from __future__ import annotations

import argparse
import copy
import json
from functools import partial

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.dip_rules import measure_event_rule
from phantomjam.events import (DT, STATUS_ANALYSED, detect_slowdowns, makridis_comparison,
                               stretches, time_block_cut)
from phantomjam.events_v2 import family, pair_quality, run_campaign_v2, summarise_v2, summary_markdown_v2
from phantomjam.events_v3 import (_cls, _lab, label_table, labels_by, load_v3_config, measure_event_v3,
                                  small_type, with_floor)

AMENDMENT3 = "Docs/prereg_amendment_3.md (commit 79e9d06)"
TAG = "amended analysis (3)"
TRUNC = ("follower_truncated", "direct_leader_truncated")
CLASSES = ("grows", "dies", "dead_band")


def load_v4_config(path: str = "Configs/events_v4.toml") -> tuple[dict, dict, dict, dict]:
    """(registered events config, v2 config, v3 config, v4 config)."""
    cfg4 = load_config(path)
    cfg, cfg2, cfg3 = load_v3_config(cfg4["base"])
    return cfg, cfg2, cfg3, cfg4


def dip_params(cfg4: dict) -> dict:
    d = cfg4["dip_v4"]
    return {k: d[k] for k in ("rule", "arrive_tol_mps", "cap_s", "rise_mps", "hold_s", "return_tol_mps")}


# ---------------------------------------------------------------- A9 reading 3
def next_fall_index(t: np.ndarray, leader_v: np.ndarray, a1: int, ev: dict) -> int | None:
    """Fall start of the first leader slowdown detected (prereg 3.2) on the leader stretch that
    contains the event, with fall start after the event's window end (sample a1 - 1)."""
    ok = np.isfinite(leader_v)
    if len(t) > 1:
        ok[1:] &= np.abs(np.diff(t) - DT) < 1e-6
    for s0, s1 in stretches(ok):
        if s0 <= a1 - 1 < s1:
            for s in detect_slowdowns(leader_v[s0:s1], ev):
                if s0 + s.k_fall > a1 - 1:
                    return s0 + s.k_fall
            return None
    return None


V3_COLS = ("D", "label_105", "label_102", "label_100", "no_label_reason", "foll_depth", "lead_depth",
           "foll_min", "lead_min", "foll_end_reason", "lower_before_cap", "foll_search_end")


def measure_event_v4(t: np.ndarray, leader_v: np.ndarray, cars: dict, a0: int, kf: int, a1: int,
                     cfg: dict, *, cfg3: dict, cfg4: dict, lead_pos: int, floor: float,
                     compare_v3: bool) -> tuple[dict, list[dict]]:
    """Drop-in for phantomjam.events.measure_event under amendment 3."""
    dip = dip_params(cfg4)
    k_next = next_fall_index(t, leader_v, a1, cfg["event"])
    k_bound = (k_next - 1) if (cfg4["dip_v4"]["next_slowdown_boundary"] and k_next is not None) \
        else None
    extra, rows = measure_event_rule(t, leader_v, cars, a0, kf, a1, cfg, dip=dip, floor=floor,
                                     lead_pos=lead_pos, k_bound=k_bound)
    extra = {**extra, "t_next_fall": float(t[k_next]) if k_next is not None else np.nan}
    # A9 reading 10 (W1 check redone): the same rule without the next-slowdown boundary, to the cap
    _, rows_cap = (measure_event_rule(t, leader_v, cars, a0, kf, a1, cfg, dip=dip, floor=floor,
                                      lead_pos=lead_pos, k_bound=None) if k_bound is not None
                   else (None, rows))
    rows3 = measure_event_v3(t, leader_v, cars, a0, kf, a1, cfg, cfg3=cfg3, lead_pos=lead_pos)[1] \
        if compare_v3 else [None] * len(rows)
    out = []
    for r, rc, r3 in zip(rows, rows_cap, rows3):
        q = dict(r)
        q["t_next_fall"] = extra["t_next_fall"]
        q["foll_lower_before_cap"] = r["foll_min"] - rc["foll_min"]
        q["lead_lower_before_cap"] = r["lead_min"] - rc["lead_min"]
        q["lower_before_cap"] = bool(max(q["foll_lower_before_cap"], q["lead_lower_before_cap"])
                                     > dip["rise_mps"])
        if r3 is not None:
            q.update({f"{k}_v3": r3[k] for k in V3_COLS})
        out.append(q)
    return extra, out


# ---------------------------------------------------------------- campaigns
def external_split(name: str, camps: dict, cfg4: dict) -> dict:
    """A10 reading 6: prereg 5's time-block rule on every run of a new dataset."""
    pairs = pd.read_parquet(resolve(camps["campaign"][name]["pairs"]), columns=["run_id"])
    s = cfg4["split_external"]
    return {"test": [], "val": [], "time_blocks": {"runs": sorted(pairs["run_id"].astype(str).unique()),
                                                   "test_fraction": s["test_fraction"],
                                                   "buffer_s": s["buffer_s"]}}


def run_campaign_v4(name: str, camps: dict, cfg: dict, cfg2: dict, cfg3: dict, cfg4: dict,
                    split_cfg: dict | None, quality: dict, external: bool):
    floor = cfg4["floor"]["dataset"][name] if external else cfg4["floor"]["min_leader_depth_mps"]
    mf = lambda lp: partial(measure_event_v4, cfg3=cfg3, cfg4=cfg4, lead_pos=lp,  # noqa: E731
                            floor=floor, compare_v3=not external)
    cands, events, prs = run_campaign_v2(name, camps, cfg, cfg2, split_cfg, quality, measure_for=mf)
    return cands, events, prs, floor


# ---------------------------------------------------------------- summaries
def counts(s: pd.Series) -> dict:
    c = _cls(s).value_counts()
    return {x: int(c.get(x, 0)) for x in CLASSES}


def d_quantiles(d: pd.Series) -> dict:
    d = d.dropna()
    if not len(d):
        return {"n": 0}
    q = np.percentile(d, [0, 10, 25, 50, 75, 90, 100])
    return {"n": int(len(d)), **{k: round(float(v), 4) for k, v in zip(
        ("min", "p10", "p25", "median", "p75", "p90", "max"), q)}}


def change_reason(r: pd.Series) -> str:
    """Why a pair's label at 1.05 differs between v3 and v4."""
    r3, r4 = r["no_label_reason_v3"], r["no_label_reason"]
    if pd.notna(r3) and pd.isna(r4):
        return f"no D in v3 ({r3}); D under v4"
    if pd.isna(r3) and pd.notna(r4):
        return f"D in v3; no D under v4 ({r4})"
    parts = []
    for who, a, b, end3 in (("follower", r["foll_depth_v3"], r["foll_depth"], r["foll_end_reason_v3"]),
                            ("direct leader", r["lead_depth_v3"], r["lead_depth"], None)):
        if abs(b - a) > 1e-9:
            why = ""
            if b > a:
                why = " (v3 search stopped at a 0.5 m/s rise before the lower point)" \
                    if who == "follower" and end3 == "rise" else " (v3 search stopped earlier)"
            elif r["foll_end_reason"] == "next_slowdown":
                why = " (v4 search ended at the next slowdown)"
            parts.append(f"{who} depth {a:.2f} -> {b:.2f} m/s{why}")
    return "; ".join(parts) or "no depth change"


def summarise_v4(name: str, cands, events, prs, cfg: dict, cfg4: dict, quality: dict, floor: float,
                 external: bool, cut: dict | None = None) -> dict:
    summ = summarise_v2(name, cands, events, prs, with_floor(cfg, floor), quality)
    summ["analysis"] = f"{TAG} ({AMENDMENT3})"
    summ["dip_rule"] = cfg4["dip_v4"]["rule"]
    summ["next_slowdown_boundary"] = cfg4["dip_v4"]["next_slowdown_boundary"]
    summ["floor_mps"] = floor
    summ["dataset_kind"] = "external (A10)" if external else "openACC"
    if not len(prs):
        return summ
    thr = cfg["labels"]["thresholds"]
    st = cfg["small_type"]
    test = prs[prs["split"] == "test"]
    summ["labels_type_setting"] = {"all": labels_by(prs, ["family", "setting"], thr),
                                   "test": labels_by(test, ["family", "setting"], thr) if len(test) else []}
    lab_all = prs[prs["scored"] & prs["label"].notna()]
    lab_test = lab_all[lab_all["split"] == "test"]
    summ["small_type_rule"] = {
        "test_pooled": small_type(lab_test, st),
        "test_by_type": {str(c): small_type(g, st) for c, g in lab_test.groupby("controller_type")},
        "all_pooled": small_type(lab_all, st),
        "all_by_type": {str(c): small_type(g, st) for c, g in lab_all.groupby("controller_type")},
        "test_pooled_excl_last5": small_type(lab_test[~lab_test["foll_min_in_last_5s"]], st),
        "test_pooled_excl_w1": small_type(lab_test[~lab_test["lower_before_cap"]], st)}
    if external:
        summ["small_type_rule"].pop("test_pooled_excl_last5")
    summ["D_distribution"] = {
        sp: {str(c): d_quantiles(g["D"]) for c, g in sub.groupby("controller_type")}
        for sp, sub in (("all", prs), ("test", test))}
    by = {}
    for ct, g in prs.groupby("controller_type"):
        withD = g[g["D"].notna()]
        by[str(ct)] = {
            "pairs": int(len(g)), "with_D": int(len(withD)),
            "no_label": {str(k): int(v) for k, v in g["no_label_reason"].value_counts().items()},
            "floor_removed_by_position": {int(k): int(v) for k, v in g[
                g["no_label_reason"] == "leader_dip_below_floor"].groupby("position").size().items()},
            "search_end": {str(k): int(v) for k, v in g["foll_end_reason"].value_counts().items()},
            "follower_truncated_by_end": {str(k): int(v) for k, v in g[
                g["no_label_reason"] == TRUNC[0]]["foll_end_reason"].value_counts().items()},
            "low_point_last5": int(g["foll_min_in_last_5s"].sum()),
            "w1_flagged": int(withD["lower_before_cap"].sum()),
            "labels_105": counts(withD["label_105"]),
            "labels_105_excl_w1": counts(withD.loc[~withD["lower_before_cap"], "label_105"]),
        }
    summ["by_type"] = by
    if "D_v3" in prs.columns:
        ch = {}
        rows = []
        for ct, g in prs.groupby("controller_type"):
            v3 = np.where(g["D_v3"].isna(), "no_D", _cls(g["label_105_v3"]))
            v4 = np.where(g["D"].isna(), "no_D", _cls(g["label_105"]))
            tab = pd.crosstab(pd.Series(v3, name="v3"), pd.Series(v4, name="v4"))
            ch[str(ct)] = {f"{a}->{b}": int(tab.loc[a, b]) for a in tab.index for b in tab.columns
                           if tab.loc[a, b]}
            for (_, r), a, b in zip(g.iterrows(), v3, v4):
                if a != b:
                    rows.append({"event_id": r["event_id"], "position": int(r["position"]),
                                 "controller_type": str(ct), "split": r["split"],
                                 "D_v3": None if pd.isna(r["D_v3"]) else round(float(r["D_v3"]), 3),
                                 "D_v4": None if pd.isna(r["D"]) else round(float(r["D"]), 3),
                                 "label_v3": a, "label_v4": b, "w1_flag_v3": bool(r["lower_before_cap_v3"]),
                                 "why": change_reason(r)})
        summ["label_changes_105"] = ch
        summ["label_change_pairs"] = rows
        acc = lab_test[lab_test["controller_type"] == "ACC-min"]
        summ["pass2_population"] = {"pairs": int((acc["label"] == 1).sum()),
                                    "events": int(acc.loc[acc["label"] == 1, "event_id"].nunique())}
    if cut:
        tr = prs[(prs["run_id"] == cut["run_id"]) & (prs["split"] == "train")]
        summ["platoon4_search"] = {"cut": cut["cut"],
                                   "latest_training_search_end": float(tr["foll_search_end"].max())
                                   if len(tr) else None,
                                   "training_pairs_into_buffer": int(
                                       (tr["foll_search_end"] > cut["cut"] - cut["buffer"]).sum()),
                                   "training_pairs_past_cut": int((tr["foll_search_end"] >= cut["cut"]).sum())}
    if external:
        an = events[events["status"] == STATUS_ANALYSED] if len(events) else events
        summ["split_external"] = {"events_by_split": an["split"].value_counts().to_dict() if len(an) else {},
                                  "split_boundary_events": int((events["status"] == "split_boundary").sum())
                                  if len(events) else 0}
    return summ


def small_type_rows(summ: dict) -> list[str]:
    st = summ.get("small_type_rule")
    if not st:
        return []
    L = ["| Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    def row(nm, r):
        return (f"| {nm} | {r['grow_pairs']} | {r['die_pairs']} | {r['grow_events']} | {r['die_events']} | "
                f"{'yes' if r['judged'] else 'no'} | {'yes' if r['wide_interval'] else 'no'} |")
    L.append(row("test, pooled", st["test_pooled"]))
    for c, r in st["test_by_type"].items():
        L.append(row(f"test, {c}", r))
    if "test_pooled_excl_last5" in st:
        L.append(row("test, pooled, low point in last 5 s excluded", st["test_pooled_excl_last5"]))
    L.append(row("test, pooled, W1-flagged pairs excluded", st["test_pooled_excl_w1"]))
    L.append(row("all pairs, pooled", st["all_pooled"]))
    for c, r in st["all_by_type"].items():
        L.append(row(f"all pairs, {c}", r))
    return L


def v4_markdown(summ: dict) -> list[str]:
    L = ["## Per controller type: search end, truncation, floor and the W1 check (A9 readings 3, 5, 10)", "",
         "Search end: cap / data (speed missing) / next_slowdown (A9 reading 3). W1 flagged: the follower "
         "or its direct leader goes more than 0.5 m/s below its v4 dip between the end of its search and "
         "the cap. Labels at 1.05 (grows / dies / dead band) over pairs with D.", "",
         "| Type | Pairs | With D | No D (reason: n) | Floor removals by position | Search end | "
         "Follower truncated by end | Low point in last 5 s | W1 flagged | 1.05 | 1.05 without W1-flagged |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for ct, r in summ["by_type"].items():
        L.append(f"| {ct} | {r['pairs']} | {r['with_D']} | "
                 f"{', '.join(f'{k}: {v}' for k, v in r['no_label'].items()) or '-'} | "
                 f"{', '.join(f'pos {k}: {v}' for k, v in r['floor_removed_by_position'].items()) or '-'} | "
                 f"{', '.join(f'{k} {v}' for k, v in r['search_end'].items())} | "
                 f"{', '.join(f'{k} {v}' for k, v in r['follower_truncated_by_end'].items()) or '-'} | "
                 f"{r['low_point_last5']} | {r['w1_flagged']} | {_lab(r['labels_105'])} | "
                 f"{_lab(r['labels_105_excl_w1'])} |")
    L += ["", "## D distribution per type (pairs with D)", "",
          "| Set | Type | n | min | 10% | 25% | median | 75% | 90% | max |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for sp, dd in summ["D_distribution"].items():
        for ct, q in dd.items():
            if q["n"]:
                L.append(f"| {sp} | {ct} | {q['n']} | {q['min']:.3f} | {q['p10']:.3f} | {q['p25']:.3f} | "
                         f"{q['median']:.3f} | {q['p75']:.3f} | {q['p90']:.3f} | {q['max']:.3f} |")
    L += ["", "## Small-type rule (primary label, scored pairs; units = scoring units)", ""] + \
        small_type_rows(summ)
    if "pass2_population" in summ and summ["campaign"] == "astazero":
        pp = summ["pass2_population"]
        L += ["", f"Pass 2 population (ACC-min test pairs labelled grows, amended (3)): {pp['pairs']} "
              f"pairs from {pp['events']} events."]
    if "platoon4_search" in summ:
        ps = summ["platoon4_search"]
        L += ["", f"platoon4 cut at {ps['cut']:.1f} s: latest training search end "
              f"{ps['latest_training_search_end']}; training searches into the 60 s buffer "
              f"{ps['training_pairs_into_buffer']}, past the cut {ps['training_pairs_past_cut']}."]
    if "sensitivity_no_split" in summ:
        sn = summ["sensitivity_no_split"]
        L += ["", "Report only (not the amended analysis): with no time-block split, events by status "
              f"{sn['events_by_status']}; {sn['pairs']} pairs, {sn['with_D']} with D; labels at 1.05 by "
              "type " + "; ".join(f"{k} {_lab(v)}" for k, v in sn["labels_105_by_type"].items()) + "."]
    if "split_external" in summ:
        se = summ["split_external"]
        L += ["", f"Split (A10 reading 6, last 30% of each run, 60 s buffer): analysed events by split "
              f"{se['events_by_split']}; events excluded at the cut (split boundary) "
              f"{se['split_boundary_events']}."]
    if "label_changes_105" in summ:
        L += ["", "## Label at 1.05: v3 to v4, per type", "", "| Type | Changes (v3 -> v4: count) |",
              "| --- | --- |"]
        for ct, r in summ["label_changes_105"].items():
            L.append(f"| {ct} | " + ", ".join(f"{k}: {v}" for k, v in r.items()) + " |")
        rows = summ["label_change_pairs"]
        L += ["", f"## Every pair whose 1.05 label differs from v3 ({len(rows)})", "",
              "| Event | Pos | Type | Split | D v3 | D v4 | v3 | v4 | W1-flagged in v3 | Why |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            L.append(f"| {r['event_id']} | {r['position']} | {r['controller_type']} | {r['split']} | "
                     f"{r['D_v3'] if r['D_v3'] is not None else '-'} | "
                     f"{r['D_v4'] if r['D_v4'] is not None else '-'} | {r['label_v3']} | {r['label_v4']} | "
                     f"{'yes' if r['w1_flag_v3'] else 'no'} | {r['why']} |")
    return L + [""]


def summary_markdown_v4(summ: dict, prs: pd.DataFrame) -> str:
    name = summ["campaign"]
    body = summary_markdown_v2(summ, prs).split("\n")
    i = body.index("## Data quality per pair (A2)")
    head = [f"# Event extraction summary: {name} ({TAG})", "",
            f"**{TAG[0].upper() + TAG[1:]}**, under {AMENDMENT3}: A9 dip rule {summ['dip_rule']} (lowest "
            "speed over the capped search, ended before the next leader slowdown), direct-leader floor "
            f"{summ['floor_mps']} m/s ({'A10' if summ['dataset_kind'].startswith('external') else 'A6'}), "
            "on the events of amendment 1 (same event ids). v1, v2 and v3 are unchanged. Produced by "
            f"`python -m phantomjam.events_v4`. Data: `Data/processed/{name}/events_v4.parquet` "
            "(git-ignored).", ""]
    if summ["pairs"]:
        lt = summ["labels_type_setting"]
        head += ["## Labels per controller type and headway setting (amended (3))", "",
                 "Pairs with D; grows / dies / dead band.", "", "### All pairs", ""]
        head += label_table(lt["all"], ["family", "setting"])
        head += ["", "### Test set", ""]
        head += label_table(lt["test"], ["family", "setting"]) if lt["test"] else ["No test pair."]
        head += [""] + v4_markdown(summ)
    elif "sensitivity_no_split" in summ:
        sn = summ["sensitivity_no_split"]
        head += ["No analysed event under A10. Report only (not the amended analysis): with no "
                 f"time-block split, events by status {sn['events_by_status']}; {sn['pairs']} pairs, "
                 f"{sn['with_D']} with D; labels at 1.05 by type "
                 + "; ".join(f"{k} {_lab(v)}" for k, v in sn["labels_105_by_type"].items()) + ".", ""]
    return "\n".join(head + body[i:])


def headline(prs: pd.DataFrame, label_col: str = "label_105", D_col: str = "D") -> dict:
    d = prs[prs[D_col].notna()] if len(prs) else prs
    t = d[d["split"] == "test"] if len(d) else d

    def f(x):
        c = _cls(x[label_col]).value_counts() if len(x) else {}
        return f"{c.get('grows', 0)} / {c.get('dies', 0)} / {c.get('dead_band', 0)}"
    return {"events": int(prs["event_id"].nunique()) if len(prs) else 0, "pairs": int(len(prs)),
            "with_D": int(len(d)), "all": f(d), "test": f(t)}


def overview_markdown_v4(all_summ: dict, prev: dict, cfg4: dict) -> str:
    L = [f"# {TAG[0].upper() + TAG[1:]}: events v4 over all campaigns and datasets", "",
         f"**{TAG[0].upper() + TAG[1:]}** under {AMENDMENT3}: A9 dip rule R2 with the next-slowdown "
         "boundary; openACC campaigns with the A6 floor 0.75 m/s; new datasets (A10) with their own "
         "floors and a time-block split per run. Registered (v1) `Results/events/`, amended (v2) "
         "`Results/events_v2/`, amended (2) (v3) `Results/events_v3/`. Rule check: `c9_dip_rule.md`. "
         "Floors of the new datasets: `floor_check.md`. Deviations: `deviations.md`.", "",
         "Datasets excluded by A10: " + "; ".join(f"`{k}` ({v})" for k, v in cfg4["datasets"]["excluded"].items())
         + ".", "",
         "## Pairs and labels per campaign: v1 to v4", "",
         "Labels at 1.05 over pairs with D (grows / dies / dead band).", "",
         "| Campaign | Analysis | Analysed events | Pairs | With D | 1.05, all | 1.05, test |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        for nm, p in prev.get(c, {}).items():
            L.append(f"| {c} | {nm} | {p['events']} | {p['pairs']} | {p['with_D']} | {p['all']} | {p['test']} |")
    for title, sp in (("All pairs", "all"), ("Test set", "test")):
        L += ["", f"## Labels per campaign, controller type and headway setting, {title.lower()} "
              "(amended (3))", ""]
        rows = [{"campaign": c, **r} for c, s in all_summ.items()
                for r in s.get("labels_type_setting", {}).get(sp, [])]
        L += label_table(rows, ["campaign", "family", "setting"]) if rows else ["No pair."]
    L += ["", "## Small-type rule per set (primary label 1.05, scored pairs)", "",
          "| Campaign | Set | Growing pairs | Dying pairs | Growing units | Dying units | Meets rule | Wide interval |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        for row in small_type_rows(s)[2:]:
            L.append(f"| {c} " + row)
    L += ["", "## W1 check redone and search ends, per campaign and type", "",
          "| Campaign | Type | Pairs with D | W1 flagged | Search end | 1.05 | 1.05 without W1-flagged |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        for ct, r in s.get("by_type", {}).items():
            L.append(f"| {c} | {ct} | {r['with_D']} | {r['w1_flagged']} | "
                     f"{', '.join(f'{k} {v}' for k, v in r['search_end'].items())} | "
                     f"{_lab(r['labels_105'])} | {_lab(r['labels_105_excl_w1'])} |")
    L += ["", "## Label changes v3 -> v4 at 1.05 (openACC campaigns)", "",
          "| Campaign | Type | Changes |", "| --- | --- | --- |"]
    for c, s in all_summ.items():
        for ct, r in s.get("label_changes_105", {}).items():
            L.append(f"| {c} | {ct} | " + ", ".join(f"{k}: {v}" for k, v in r.items()) + " |")
    L += ["", "Every changed pair, with its reason: `<campaign>/summary.md`.", ""]
    L += makridis_markdown(cfg4)
    return "\n".join(L) + "\n"


def makridis_markdown(cfg4: dict) -> list[str]:
    """Makridis et al. (2020) comparison for AstaZero under v1 to v4 (prereg section 9)."""
    rows = []
    for nm, d in (("v1 (registered)", "events"), ("v2 (amended)", "events_v2"),
                  ("v3 (amended (2))", "events_v3"), ("v4 (amended (3))", "events_v4")):
        f = resolve(f"Results/{d}/astazero/summary.json")
        if f.exists():
            mk = json.loads(f.read_text()).get("makridis_comparison")
            if mk:
                rows.append((nm, mk))
    if not rows:
        return []
    ref = rows[0][1]["reference"]
    L = ["## Comparison with Makridis et al. (2020), AstaZero, v1 to v4", "",
         f"Reference: {ref['events'][0]} events (Table 3) or {ref['events'][1]} (Table 2 sum); growing "
         f"pairs by position {' / '.join(map(str, ref['growing_by_position']))}, {ref['growing_pairs']} "
         f"of {ref['pairs']}. Our event rules differ, so this is a sanity check.", "",
         "| Analysis | Set | Events | Pairs | D > 1.00 by position 2 / 3 / 4 / 5 | D > 1.00 | Eq. 6 by position | Eq. 6 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for nm, mk in rows:
        for k, lab in (("all_pairs_with_D", "all pairs with D"), ("all_pairs_with_D_acc_only", "ACC only")):
            r = mk[k]
            g = lambda c: " / ".join(str(r[c]["growing_by_position"].get(str(p), r[c]["growing_by_position"].get(p, 0)))  # noqa: E731
                                     for p in (2, 3, 4, 5))
            L.append(f"| {nm} | {lab} | {r['events']} | {r['pairs']} | {g('D_gt_1')} | "
                     f"{r['D_gt_1']['growing_pairs']} of {r['pairs']} | {g('eq6')} | "
                     f"{r['eq6']['growing_pairs']} of {r['pairs']} |")
    return L + [""]


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every openACC campaign and new dataset of A10")
    ap.add_argument("--config", default="Configs/events_v4.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    ap.add_argument("--campaigns-external", default="Configs/campaigns_external.toml")
    ap.add_argument("--split", default="Configs/splits/by_run_time_blocks.toml")
    args = ap.parse_args(argv)
    cfg, cfg2, cfg3, cfg4 = load_v4_config(args.config)
    camps_o, camps_x = load_config(args.campaigns), load_config(args.campaigns_external)
    res_root = resolve("Results/events_v4")
    res_root.mkdir(parents=True, exist_ok=True)
    order = cfg4["datasets"]["openacc"] + cfg4["datasets"]["external"]
    names = order if args.all else args.campaign
    done = {}
    for name in names:
        external = name in cfg4["datasets"]["external"]
        camps = camps_x if external else camps_o
        q = pair_quality(name, camps, cfg2["pair_quality"])
        if not q["passes"]:
            print(f"{name}: fails A2 ({'; '.join(q['fails'])}), skipped")
            continue
        split_cfg = (external_split(name, camps, cfg4) if external else
                     load_config(args.split) if name == "astazero" else None)
        cands, events, prs, floor = run_campaign_v4(name, camps, cfg, cfg2, cfg3, cfg4, split_cfg, q,
                                                    external)
        out_dir = resolve(f"Data/processed/{name}")
        prs.to_parquet(out_dir / "events_v4.parquet", index=False)
        events.to_parquet(out_dir / "event_list_v4.parquet", index=False)
        cands.to_parquet(out_dir / "candidates_v4.parquet", index=False)
        cut = None
        if name == "astazero":
            pairs = pd.read_parquet(resolve(camps["campaign"][name]["pairs"]), columns=["run_id", "t"])
            tb = split_cfg["time_blocks"]
            rid = tb["runs"][0]
            cut = {"run_id": rid, "buffer": tb["buffer_s"],
                   "cut": time_block_cut(pairs[pairs["run_id"] == rid], tb["test_fraction"])}
        summ = summarise_v4(name, cands, events, prs, cfg, cfg4, q, floor, external, cut)
        if name == "astazero" and len(prs):
            summ["makridis_comparison"] = makridis_comparison(events, prs, cfg)
        if external:                           # report only (deviations): no time-block split
            _, ev0, pr0, _ = run_campaign_v4(name, camps, cfg, cfg2, cfg3, cfg4, None, q, external)
            summ["sensitivity_no_split"] = {
                "events_by_status": ev0["status"].value_counts().to_dict() if len(ev0) else {},
                "pairs": int(len(pr0)), "with_D": int(pr0["D"].notna().sum()) if len(pr0) else 0,
                "labels_105_by_type": {str(c): counts(g.loc[g["D"].notna(), "label_105"])
                                       for c, g in pr0.groupby("controller_type")} if len(pr0) else {}}
        res = res_root / name
        res.mkdir(parents=True, exist_ok=True)
        (res / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        (res / "summary.md").write_text(summary_markdown_v4(summ, prs))
        done[name] = summ
        print(name, json.dumps({k: summ.get(k) for k in ("analysed_events", "pairs", "with_D",
                                                          "no_label")}, default=str))
    all_summ, prev = {}, {}
    for c in order:
        f = res_root / c / "summary.json"
        if c in done:
            all_summ[c] = done[c]
        elif f.exists():
            all_summ[c] = json.loads(f.read_text())
        else:
            continue
        d = resolve(f"Data/processed/{c}")
        prev[c] = {}
        for nm, fn in (("v1 (registered)", "events.parquet"), ("v2 (amended)", "events_v2.parquet"),
                       ("v3 (amended (2))", "events_v3.parquet"), ("v4 (amended (3))", "events_v4.parquet")):
            if (d / fn).exists():
                prev[c][nm] = headline(pd.read_parquet(d / fn))
    (res_root / "summary.md").write_text(overview_markdown_v4(all_summ, prev, cfg4))


if __name__ == "__main__":
    main()
