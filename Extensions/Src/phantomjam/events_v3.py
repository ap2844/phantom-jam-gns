"""Amended analysis (2): follower-driven dip window (A5) and direct-leader dip floor (A6),
Docs/prereg_amendment_2.md.

Events, windows, merging, exclusions and the split are amendment 1's (phantomjam.events_v2, which
builds on phantomjam.events); only each car's dip, D and the labels change. Both rules sit behind
flags in Configs/events_v3.toml: rule = "window" with floor 1.0 reproduces v2 exactly. v1 and v2
outputs are never touched; v3 event ids are the v2 ids (the events are the same).

Usage:  python -m phantomjam.events_v3 --campaign astazero      (or --all: every campaign passing A2)
Outputs (git-ignored): Data/processed/<campaign>/events_v3.parquet (one row per event x pair),
event_list_v3.parquet, candidates_v3.parquet. Summaries: Results/events_v3/<campaign>/summary.*,
Results/events_v3/summary.md (all campaigns).
"""
from __future__ import annotations

import argparse
import copy
import json
from functools import partial

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.events import (DT, STATUS_ANALYSED, label, makridis_comparison, measure_event,
                               n_samples, time_block_cut)
from phantomjam.events_v2 import (RULE_V2, family, load_v2_config, pair_quality, run_campaign_v2,
                                  summarise_v2, summary_markdown_v2)

AMENDMENT2 = "Docs/prereg_amendment_2.md (commit 8c0e52e)"
TAG = "amended analysis (2)"
TRUNC = ("follower_truncated", "direct_leader_truncated")


def load_v3_config(path: str = "Configs/events_v3.toml") -> tuple[dict, dict, dict]:
    """(registered events config, v2 config, v3 config)."""
    cfg3 = load_config(path)
    cfg, cfg2 = load_v2_config(cfg3["base"])
    return cfg, cfg2, cfg3


def with_floor(cfg: dict, floor: float) -> dict:
    c = copy.deepcopy(cfg)
    c["pair"]["min_leader_depth_mps"] = floor
    return c


# ---------------------------------------------------------------- A5: one car's dip
def grid_end(t: np.ndarray, k0: int) -> int:
    """Last index of the regular 0.1 s grid that starts at k0."""
    brk = np.flatnonzero(np.abs(np.diff(t[k0:]) - DT) >= 1e-6)
    return k0 + int(brk[0]) if brk.size else len(t) - 1


def car_dip(v: np.ndarray, present: np.ndarray, a0: int, kf: int, k_arr: int, k_cap: int,
            k_grid: int, rise: float) -> dict:
    """A5 readings 3 and 5 for one follower car (absolute sample indices).

    Start level: mean over [a0, kf). The search runs from kf; the stop test applies from k_arr: stop
    at the first k >= k_arr with v[k] >= min(v[k_arr..k]) + rise. Without a stop the search ends at
    k_cap, or at the last sample before the car's speed goes missing (or the grid breaks), if earlier.
    The dip is the lowest speed over [kf, end]. Still falling: no stop and the end sample is strictly
    below every earlier sample of [kf, end].
    """
    k_hi = min(k_cap, k_grid, len(v) - 1)
    ok = present[kf:k_hi + 1] & np.isfinite(v[kf:k_hi + 1])
    miss = np.flatnonzero(~ok)
    k_end = kf + int(miss[0]) - 1 if miss.size else k_hi
    if k_end < k_arr:
        raise ValueError("search ends before the leader's arrival (window not fully present)")
    s2 = v[k_arr:k_end + 1]
    hit = np.flatnonzero(s2 >= np.minimum.accumulate(s2) + rise)
    stopped = bool(hit.size)
    k_last = k_arr + int(hit[0]) if stopped else k_end
    span = v[kf:k_last + 1]
    low = float(span.min())
    start = float(v[a0:kf].mean())
    still = bool(not stopped and span.size > 1 and span[-1] < span[:-1].min())
    return {"start": start, "low": low, "depth": start - low, "k_min": kf + int(np.argmin(span)),
            "k_last": k_last, "stopped": stopped, "still_falling": still,
            "end_reason": "rise" if stopped else ("cap" if k_end == k_cap else "data"),
            "span": span, "low_to_end": float(v[kf:k_end + 1].min())}


def window_dip(v: np.ndarray, a0: int, kf: int, a1: int) -> dict:
    """Amendment 1's dip on the event window (the platoon leader under A5 reading 2)."""
    span = v[kf:a1]
    start = float(v[a0:kf].mean())
    low = float(span.min())
    return {"start": start, "low": low, "depth": start - low, "k_min": kf + int(np.argmin(span)),
            "k_last": a1 - 1, "stopped": False, "still_falling": False, "end_reason": "window",
            "span": span, "low_to_end": low}


def measure_event_v3(t: np.ndarray, leader_v: np.ndarray, cars: dict, a0: int, kf: int, a1: int,
                     cfg: dict, *, cfg3: dict, lead_pos: int) -> tuple[dict, list[dict]]:
    """Drop-in for phantomjam.events.measure_event under amendment 2.

    cfg is the registered config (floor 1 m/s); the A6 floor comes from cfg3. With rule "window"
    this is measure_event with the cfg3 floor, i.e. amendment 1 when that floor is 1.0.
    """
    d3, pr = cfg3["dip_v3"], cfg["pair"]
    cfg_f = with_floor(cfg, cfg3["floor"]["min_leader_depth_mps"])
    if d3["rule"] == "window":
        return measure_event(t, leader_v, cars, a0, kf, a1, cfg_f)
    if d3["rule"] != "follower_driven":
        raise ValueError(f"unknown dip rule {d3['rule']!r}")
    floor = cfg_f["pair"]["min_leader_depth_mps"]
    extra, rows = measure_event(t, leader_v, cars, a0, kf, a1, cfg_f)   # types, start levels, h
    _, rows_v2 = measure_event(t, leader_v, cars, a0, kf, a1, cfg)      # v2 exactly, for comparison
    lead_dip = leader_v[kf:a1]
    k_arr = kf + int(np.flatnonzero(lead_dip <= lead_dip.min() + d3["arrive_tol_mps"])[0])
    k_cap = k_arr + n_samples(d3["cap_s"])
    k_grid = grid_end(t, kf)
    t_arr3, t_cap = float(t[k_arr]), round(float(t[k_arr]) + d3["cap_s"], 1)
    extra = {**extra, "t_arr3": t_arr3, "t_cap": t_cap}
    rise = d3["rise_mps"]
    dip = {p: car_dip(cars[p]["v"], cars[p]["present"], a0, kf, k_arr, k_cap, k_grid, rise)
           for p in sorted(cars)}
    # report only (deviation W1): A5 read literally, stop test and running minimum from t_fall
    lit = {p: car_dip(cars[p]["v"], cars[p]["present"], a0, kf, kf, k_cap, k_grid, rise)
           for p in sorted(cars)}
    n_last = n_samples(pr["min_in_last_s"])
    mk_ref = float(leader_v[a0:kf].max())
    lab = cfg["labels"]
    out = []
    for r, r2 in zip(rows, rows_v2):
        p = r["position"]
        f = dip[p]
        if p - 1 == lead_pos:
            ld = ld_lit = window_dip(cars[p]["v_lead"], a0, kf, a1)
        elif p - 1 in dip:
            ld, ld_lit = dip[p - 1], lit[p - 1]
        else:                                   # direct leader not a passing pair (A5 reading 4)
            ld = car_dip(cars[p]["v_lead"], cars[p]["present"], a0, kf, k_arr, k_cap, k_grid, rise)
            ld_lit = car_dip(cars[p]["v_lead"], cars[p]["present"], a0, kf, kf, k_cap, k_grid, rise)
        if r["no_label_reason"] == "controller_change":
            reason = "controller_change"
        elif f["still_falling"]:
            reason = "follower_truncated"
        elif ld["still_falling"]:
            reason = "direct_leader_truncated"
        elif ld["depth"] < floor:
            reason = "leader_dip_below_floor"
        else:
            reason = None
        D = f["depth"] / ld["depth"] if reason is None else np.nan
        sf, sl = f["span"], ld["span"]
        linf_f = float(np.abs(sf - f["start"]).max())
        linf_l = float(np.abs(sl - ld["start"]).max())
        q = dict(r)
        q.update({
            "lead_start": ld["start"], "lead_min": ld["low"], "lead_depth": ld["depth"],
            "foll_start": f["start"], "foll_min": f["low"], "foll_depth": f["depth"],
            "t_foll_min": float(t[f["k_min"]]), "D": D, "no_label_reason": reason,
            "scored": bool(reason is None and r["v_prefall"] >= pr["min_prefall_speed_mps"]),
            "foll_recovered": bool(sf[-1] >= f["start"] - pr["non_recovered_tol_mps"]),
            "foll_min_in_last_5s": bool(not f["stopped"] and f["k_min"] > f["k_last"] - n_last),
            "makridis_foll": mk_ref - f["low"], "makridis_lead": mk_ref - ld["low"],
            "ciuffo_linf_foll": linf_f, "ciuffo_linf_lead": linf_l,
            "ciuffo_ratio": linf_f / linf_l if linf_l > 0 else np.nan,
        })
        q["makridis_grows"] = bool(q["makridis_foll"] > q["makridis_lead"])
        for thr in lab["thresholds"]:
            q[f"label_{int(round(thr * 100))}"] = label(D, thr)
        prim = q[f"label_{int(round(lab['primary'] * 100))}"]
        q["label"] = prim if q["scored"] else np.nan
        q.update({
            "t_arr3": t_arr3, "t_cap": t_cap, "foll_search_end": float(t[f["k_last"]]),
            "foll_end_reason": f["end_reason"], "foll_still_falling": f["still_falling"],
            "lead_still_falling": ld["still_falling"],
            "foll_early_stop": bool(f["stopped"] and f["low"] > f["start"] - rise),
            "D_v2": r2["D"], "no_label_reason_v2": r2["no_label_reason"],
            "lead_depth_v2": r2["lead_depth"], "foll_min_in_last_5s_v2": r2["foll_min_in_last_5s"],
            **{f"{k}_v2": r2[k] for k in r2 if k.startswith("label_")},
        })
        # report only (deviation W1): how far below its v3 dip each car goes before the cap
        q["foll_lower_before_cap"] = f["low"] - f["low_to_end"]
        q["lead_lower_before_cap"] = ld["low"] - ld["low_to_end"]
        q["lower_before_cap"] = bool(max(q["foll_lower_before_cap"], q["lead_lower_before_cap"])
                                     > rise)
        fl = lit[p]
        ok_lit = (reason is None or reason == "leader_dip_below_floor") and not (
            fl["still_falling"] or ld_lit["still_falling"]) and ld_lit["depth"] >= floor
        q["D_a5_literal"] = fl["depth"] / ld_lit["depth"] if ok_lit and reason is None else np.nan
        out.append(q)
    return extra, out


# ---------------------------------------------------------------- summaries
CLS = {1.0: "grows", 0.0: "dies"}


def _cls(s: pd.Series) -> pd.Series:
    return s.map(CLS).fillna("dead_band")


def labels_by(prs: pd.DataFrame, keys: list[str], thresholds: list[float]) -> list[dict]:
    """grows / dies / dead band at each threshold over pairs with D, grouped by keys."""
    d = prs[prs["D"].notna()].assign(family=lambda x: x["controller_type"].map(family))
    out = []
    for k, g in d.groupby(keys, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k)) | {"events": int(g["event_id"].nunique()), "pairs_with_D": len(g),
                                  "scored": int(g["scored"].sum())}
        for thr in thresholds:
            c = _cls(g[f"label_{int(round(thr * 100))}"]).value_counts()
            r[str(thr)] = {x: int(c.get(x, 0)) for x in ("grows", "dies", "dead_band")}
        kk = g[~g["foll_min_in_last_5s"]]
        c = _cls(kk["label_105"]).value_counts()
        r["1.05_excl_last5"] = {x: int(c.get(x, 0)) for x in ("grows", "dies", "dead_band")}
        r["foll_min_in_last_5s"] = int(g["foll_min_in_last_5s"].sum())
        out.append(r)
    return out


def small_type(d: pd.DataFrame, st: dict) -> dict:
    g, dd = d[d["label"] == 1], d[d["label"] == 0]
    r = {"grow_pairs": int(len(g)), "die_pairs": int(len(dd)),
         "grow_events": int(g["unit_id"].nunique()), "die_events": int(dd["unit_id"].nunique())}
    r["judged"] = bool(min(r["grow_pairs"], r["die_pairs"]) >= st["min_pairs_per_class"]
                       and min(r["grow_events"], r["die_events"]) >= st["min_events_per_class"])
    r["wide_interval"] = bool(r["judged"] and min(r["grow_pairs"], r["die_pairs"])
                              < st["wide_interval_below"])
    return r


def a8_counts(prs: pd.DataFrame, events: pd.DataFrame, cfg: dict, cfg3: dict) -> dict:
    """A8: floor removals (both floors), truncation, the low-point check, v2 -> v3 label changes."""
    out = {}
    eligible = prs["no_label_reason"].isna() | (prs["no_label_reason"] == "leader_dip_below_floor")
    fl = {}
    for f in cfg3["floor"]["report_floors"]:
        rm = prs[eligible & (prs["lead_depth"] < f)]
        fl[str(f)] = {"total": int(len(rm)),
                      "by_position": {int(k): int(v) for k, v in rm.groupby("position").size().items()},
                      "by_type": {str(k): int(v) for k, v in rm.groupby("controller_type").size().items()}}
    out["floor_removed"] = fl
    tr = {}
    for ct, g in prs.groupby("controller_type"):
        tr[str(ct)] = {"pairs": int(len(g)),
                       "follower_truncated": int((g["no_label_reason"] == TRUNC[0]).sum()),
                       "direct_leader_truncated": int((g["no_label_reason"] == TRUNC[1]).sum()),
                       "follower_truncated_at_missing_data": int(
                           ((g["no_label_reason"] == TRUNC[0]) & (g["foll_end_reason"] == "data")).sum()),
                       "search_end": {k: int(v) for k, v in g["foll_end_reason"].value_counts().items()},
                       "early_stop": int(g["foll_early_stop"].sum()),
                       "low_point_last5_v3": int(g["foll_min_in_last_5s"].sum()),
                       "low_point_last5_v2": int(g["foll_min_in_last_5s_v2"].sum())}
    out["by_type"] = tr
    ch = {}
    for ct, g in prs.groupby("controller_type"):
        v2 = np.where(g["D_v2"].isna(), "no_D", _cls(g["label_105_v2"]))
        v3 = np.where(g["D"].isna(), "no_D", _cls(g["label_105"]))
        tab = pd.crosstab(pd.Series(v2, name="v2"), pd.Series(v3, name="v3"))
        ch[str(ct)] = {f"{a}->{b}": int(tab.loc[a, b]) for a in tab.index for b in tab.columns
                       if tab.loc[a, b]}
    out["label_changes_105"] = ch
    an = events[events["status"] == STATUS_ANALYSED]
    held = an[an["window_rule"] == RULE_V2]
    out["held_events_t_arr_differs"] = int((np.abs(held["t_arr3"] - held["t_arr"]) > 1e-6).sum())
    out["held_events"] = int(len(held))
    return out


def w1_sensitivity(prs: pd.DataFrame, cfg: dict) -> dict:
    """Deviation W1 (report only): pairs where the follower or its direct leader goes more than
    0.5 m/s below its v3 dip before the cap, i.e. the search stopped at an earlier rise. Labels at
    1.05 with those pairs excluded, and the v3 label against A5 read literally."""
    out = {}
    d = prs[prs["D"].notna()]
    for nm, sub in (("all", d), ("test", d[d["split"] == "test"])):
        r = {}
        for ct, g in sub.groupby("controller_type"):
            c_all = _cls(g["label_105"]).value_counts()
            k = g[~g["lower_before_cap"]]
            c = _cls(k["label_105"]).value_counts()
            lit = np.where(g["D_a5_literal"].isna(), "no_D",
                           _cls(g["D_a5_literal"].map(lambda x: label_of(x, 1.05))))
            r[str(ct)] = {"pairs_with_D": int(len(g)), "flagged": int(g["lower_before_cap"].sum()),
                          "labels": {x: int(c_all.get(x, 0)) for x in ("grows", "dies", "dead_band")},
                          "labels_excl_flagged": {x: int(c.get(x, 0))
                                                  for x in ("grows", "dies", "dead_band")},
                          "literal_label_differs": int((lit != _cls(g["label_105"])).sum())}
        out[nm] = r
    return out


def label_of(D: float, thr: float) -> float:
    return label(D, thr)


def summarise_v3(name: str, cands, events, prs, cfg: dict, cfg3: dict, quality: dict,
                 cut: dict | None = None) -> dict:
    cfg_f = with_floor(cfg, cfg3["floor"]["min_leader_depth_mps"])
    summ = summarise_v2(name, cands, events, prs, cfg_f, quality)
    summ["analysis"] = f"{TAG} ({AMENDMENT2})"
    summ["dip_rule"] = cfg3["dip_v3"]["rule"]
    summ["floor_mps"] = cfg3["floor"]["min_leader_depth_mps"]
    if not len(prs):
        return summ
    thr = cfg["labels"]["thresholds"]
    test = prs[prs["split"] == "test"]
    summ["labels_type_setting"] = {"all": labels_by(prs, ["family", "setting"], thr),
                                   "test": labels_by(test, ["family", "setting"], thr)}
    lab_test = test[test["scored"] & test["label"].notna()]
    summ["small_type_rule_test_pooled"] = small_type(lab_test, cfg["small_type"])
    ex = lab_test[~lab_test["foll_min_in_last_5s"]]
    summ["small_type_rule_test_pooled_excl_last5"] = small_type(ex, cfg["small_type"])
    summ["a8"] = a8_counts(prs, events, cfg, cfg3)
    summ["w1_stop_sensitivity"] = w1_sensitivity(prs, cfg)
    summ["small_type_rule_test_pooled_excl_w1"] = small_type(
        lab_test[~lab_test["lower_before_cap"]], cfg["small_type"])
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
                                   "training_pairs_past_cut": int(
                                       (tr["foll_search_end"] >= cut["cut"]).sum())}
    return summ


def _lab(c: dict) -> str:
    return f"{c['grows']} / {c['dies']} / {c['dead_band']}"


def label_table(rows: list[dict], lead: list[str]) -> list[str]:
    L = ["| " + " | ".join(lead) + " | Events | Pairs with D | 1.05 | 1.02 | 1.00 | "
         "Low point in last 5 s | 1.05 without them |",
         "| " + " | ".join("---" for _ in lead) + " | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append("| " + " | ".join(str(r[k]) for k in lead) + f" | {r['events']} | "
                 f"{r['pairs_with_D']} | {_lab(r['1.05'])} | {_lab(r['1.02'])} | {_lab(r['1.0'])} | "
                 f"{r['foll_min_in_last_5s']} | {_lab(r['1.05_excl_last5'])} |")
    return L


def a8_markdown(summ: dict) -> list[str]:
    a8 = summ["a8"]
    L = ["## A8: pairs removed by the direct-leader floor (v3 depths)", "",
         "Pairs that would otherwise have a D (no controller change, no truncation) and whose direct "
         "leader dipped less than the floor.", "",
         "| Floor | Total | By position | By type |", "| --- | --- | --- | --- |"]
    for f, r in a8["floor_removed"].items():
        L.append(f"| {f} m/s{' (A6, applied)' if float(f) == summ['floor_mps'] else ' (registered)'} "
                 f"| {r['total']} | {', '.join(f'pos {k}: {v}' for k, v in r['by_position'].items()) or '-'} "
                 f"| {', '.join(f'{k}: {v}' for k, v in r['by_type'].items()) or '-'} |")
    L += ["", "## A8: truncation, search end and the low-point check, per type", "",
          "Truncated: still falling at the end of the search (A5 reading 5). Low point in the last 5 s: "
          "search ended without a 0.5 m/s rise and the lowest speed falls in its last 5 s (A5 reading 6); "
          "v2 column: the same flag on the v2 window. Early stop: search stopped by a rise before the "
          "follower fell 0.5 m/s below its start level (descriptive only).", "",
          "| Type | Pairs | Follower truncated | of which at missing data | Direct leader truncated | "
          "Search ended by rise / cap / data | Early stop | Low point in last 5 s, v3 | v2 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for ct, r in a8["by_type"].items():
        se = r["search_end"]
        L.append(f"| {ct} | {r['pairs']} | {r['follower_truncated']} | "
                 f"{r['follower_truncated_at_missing_data']} | {r['direct_leader_truncated']} | "
                 f"{se.get('rise', 0)} / {se.get('cap', 0)} / {se.get('data', 0)} | {r['early_stop']} | "
                 f"{r['low_point_last5_v3']} | {r['low_point_last5_v2']} |")
    L += ["", "## Label at 1.05: v2 to v3, per pair", "", "| Type | Changes (v2 -> v3: count) |",
          "| --- | --- |"]
    for ct, r in a8["label_changes_105"].items():
        L.append(f"| {ct} | " + ", ".join(f"{k}: {v}" for k, v in r.items()) + " |")
    w = summ.get("w1_stop_sensitivity")
    if w:
        L += ["", "## Deviation W1 (report only): searches stopped at an earlier rise", "",
              "Flagged: the follower or its direct leader goes more than 0.5 m/s below its v3 dip "
              "before the cap. Labels at 1.05 (grows / dies / dead band) with and without flagged "
              "pairs; last column: pairs whose label under A5 read literally (stop test from t_fall) "
              "differs from v3.", "",
              "| Set | Type | Pairs with D | Flagged | 1.05 | 1.05 without flagged | Literal reading "
              "differs |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for nm, rr in w.items():
            for ct, r in rr.items():
                L.append(f"| {nm} | {ct} | {r['pairs_with_D']} | {r['flagged']} | "
                         f"{_lab(r['labels'])} | {_lab(r['labels_excl_flagged'])} | "
                         f"{r['literal_label_differs']} |")
        if "small_type_rule_test_pooled_excl_w1" in summ:
            r = summ["small_type_rule_test_pooled_excl_w1"]
            L += ["", f"Pooled test set without flagged pairs: {r['grow_pairs']} growing pairs "
                  f"({r['grow_events']} events), {r['die_pairs']} dying ({r['die_events']} events); "
                  f"meets the small-type rule: {'yes' if r['judged'] else 'no'}."]
    L += ["", f"Held events whose cap anchor t_arr' differs from A1's t_arr: "
          f"{a8['held_events_t_arr_differs']} of {a8['held_events']}.", ""]
    return L


def summary_markdown_v3(summ: dict, prs: pd.DataFrame) -> str:
    name = summ["campaign"]
    body = summary_markdown_v2(summ, prs).split("\n")
    i = body.index("## Data quality per pair (A2)")
    head = [f"# Event extraction summary: {name} ({TAG})", "",
            f"**{TAG[0].upper() + TAG[1:]}**, under {AMENDMENT2}: A5 follower-driven dip window and "
            f"A6 direct-leader floor {summ['floor_mps']} m/s, on the events of amendment 1 "
            "(same event ids). v1 (registered, `Results/events/`) and v2 (amendment 1, "
            "`Results/events_v2/`) are unchanged. Produced by `python -m phantomjam.events_v3`. "
            f"Data: `Data/processed/{name}/events_v3.parquet` (git-ignored). In every table below, "
            "\"minimum in the last 5 s\" is the A5 reading 6 flag (search ended without a rise, low "
            "point in its last 5 s).", ""]
    if summ["pairs"]:
        lt = summ["labels_type_setting"]
        head += ["## Labels per controller type and headway setting (amended (2))", "",
                 "Pairs with D; grows / dies / dead band.", "", "### All pairs", ""]
        head += label_table(lt["all"], ["family", "setting"])
        head += ["", "### Test set", ""]
        head += label_table(lt["test"], ["family", "setting"]) if lt["test"] else ["No test pair."]
        sp, se = summ["small_type_rule_test_pooled"], summ["small_type_rule_test_pooled_excl_last5"]
        head += ["", "### Small-type rule on the pooled test set (primary label, scored pairs)", "",
                 "| Set | Growing pairs | Dying pairs | Growing events | Dying events | Meets rule | "
                 "Wide interval |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for nm, r in (("pooled test", sp), ("pooled test, low point in last 5 s excluded", se)):
            head.append(f"| {nm} | {r['grow_pairs']} | {r['die_pairs']} | {r['grow_events']} | "
                        f"{r['die_events']} | {'yes' if r['judged'] else 'no'} | "
                        f"{'yes' if r['wide_interval'] else 'no'} |")
        pp = summ["pass2_population"]
        head += ["", f"Pass 2 population (ACC-min test pairs labelled grows, amended (2)): "
                 f"{pp['pairs']} pairs from {pp['events']} events.", ""]
        if "platoon4_search" in summ:
            ps = summ["platoon4_search"]
            head += [f"platoon4 cut at {ps['cut']:.1f} s: latest training search end "
                     f"{ps['latest_training_search_end']}; training searches into the 60 s buffer "
                     f"{ps['training_pairs_into_buffer']}, past the cut {ps['training_pairs_past_cut']}.",
                     ""]
        head += a8_markdown(summ)
    rest = [x for x in body[i:]]
    rest = [x.replace("## Counts per controller type and headway setting",
                      "## Counts per controller type, headway setting and split") for x in rest]
    return "\n".join(head + rest)


def overview_markdown_v3(all_summ: dict, prev: dict) -> str:
    L = [f"# {TAG[0].upper() + TAG[1:]}: events v3 over all campaigns", "",
         f"**{TAG[0].upper() + TAG[1:]}** under {AMENDMENT2} (A5 follower-driven dip window, A6 "
         "direct-leader floor 0.75 m/s), on the events of amendment 1. Registered analysis (v1): "
         "`Results/events/`. Amended analysis (amendment 1, v2): `Results/events_v2/`. Floor check: "
         "`floor_check.md`. Deviations: `deviations.md`.", "",
         "## Pairs and labels per campaign: v1, v2 and v3", "",
         "Labels at 1.05 over pairs with D (grows / dies / dead band); test set in the last columns.", "",
         "| Campaign | Analysis | Analysed events | Pairs | With D | 1.05, all | 1.05, test | "
         "Pass 2 population |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        for nm, p in prev.get(c, {}).items():
            L.append(f"| {c} | {nm} | {p['events']} | {p['pairs']} | {p['with_D']} | {p['all']} | "
                     f"{p['test']} | {p['pass2']} |")
    L += ["", "## Labels per campaign, controller type and headway setting (amended (2))", "",
          "### All pairs", ""]
    rows = [{"campaign": c, **r} for c, s in all_summ.items()
            for r in s.get("labels_type_setting", {}).get("all", [])]
    L += label_table(rows, ["campaign", "family", "setting"])
    L += ["", "### Test set", ""]
    rows = [{"campaign": c, **r} for c, s in all_summ.items()
            for r in s.get("labels_type_setting", {}).get("test", [])]
    L += label_table(rows, ["campaign", "family", "setting"])
    L += ["", "## Small-type rule, pooled test set (amended (2))", "",
          "| Campaign | Set | Growing pairs | Dying pairs | Growing events | Dying events | Meets rule | "
          "Wide interval |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        for nm, k in (("pooled test", "small_type_rule_test_pooled"),
                      ("low point in last 5 s excluded", "small_type_rule_test_pooled_excl_last5"),
                      ("W1-flagged pairs excluded", "small_type_rule_test_pooled_excl_w1")):
            if k in s:
                r = s[k]
                L.append(f"| {c} | {nm} | {r['grow_pairs']} | {r['die_pairs']} | {r['grow_events']} | "
                         f"{r['die_events']} | {'yes' if r['judged'] else 'no'} | "
                         f"{'yes' if r['wide_interval'] else 'no'} |")
    L += ["", "## A8 counts per campaign", ""]
    for c, s in all_summ.items():
        if "a8" in s:
            L += [f"### {c}", ""] + a8_markdown(s)[:-1]
            L.append("")
    return "\n".join(L) + "\n"


def headline(prs: pd.DataFrame, label_col: str = "label_105", D_col: str = "D") -> dict:
    d = prs[prs[D_col].notna()] if len(prs) else prs
    t = d[d["split"] == "test"] if len(d) else d

    def f(x):
        c = _cls(x[label_col]).value_counts() if len(x) else {}
        return f"{c.get('grows', 0)} / {c.get('dies', 0)} / {c.get('dead_band', 0)}"
    acc = t[(t["controller_type"] == "ACC-min") & t["scored"]] if len(t) else t
    return {"events": int(prs["event_id"].nunique()) if len(prs) else 0, "pairs": int(len(prs)),
            "with_D": int(len(d)), "all": f(d), "test": f(t),
            "pass2": int((acc[label_col] == 1).sum()) if len(acc) else 0}


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every campaign that passes A2")
    ap.add_argument("--config", default="Configs/events_v3.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    ap.add_argument("--split", default="Configs/splits/by_run_time_blocks.toml")
    args = ap.parse_args(argv)
    cfg, cfg2, cfg3 = load_v3_config(args.config)
    camps = load_config(args.campaigns)
    res_root = resolve("Results/events_v3")
    res_root.mkdir(parents=True, exist_ok=True)
    quality = {c: pair_quality(c, camps, cfg2["pair_quality"]) for c in camps["campaign"]}
    names = [c for c, q in quality.items() if q["passes"]] if args.all else args.campaign
    done = {}
    for name in names:
        if not quality[name]["passes"]:
            print(f"{name}: fails A2 ({'; '.join(quality[name]['fails'])}), skipped")
            continue
        split_cfg = load_config(args.split) if name == "astazero" else None
        mf = lambda lp: partial(measure_event_v3, cfg3=cfg3, lead_pos=lp)  # noqa: E731
        cands, events, prs = run_campaign_v2(name, camps, cfg, cfg2, split_cfg, quality[name],
                                             measure_for=mf)
        out_dir = resolve(f"Data/processed/{name}")
        prs.to_parquet(out_dir / "events_v3.parquet", index=False)
        events.to_parquet(out_dir / "event_list_v3.parquet", index=False)
        cands.to_parquet(out_dir / "candidates_v3.parquet", index=False)
        cut = None
        if split_cfg and split_cfg.get("time_blocks", {}).get("runs"):
            pairs = pd.read_parquet(resolve(camps["campaign"][name]["pairs"]), columns=["run_id", "t"])
            tb = split_cfg["time_blocks"]
            rid = tb["runs"][0]
            cut = {"run_id": rid, "buffer": tb["buffer_s"],
                   "cut": time_block_cut(pairs[pairs["run_id"] == rid], tb["test_fraction"])}
        summ = summarise_v3(name, cands, events, prs, cfg, cfg3, quality[name], cut)
        if name == "astazero" and len(prs):
            summ["makridis_comparison"] = makridis_comparison(events, prs, cfg)
        res = res_root / name
        res.mkdir(parents=True, exist_ok=True)
        (res / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        (res / "summary.md").write_text(summary_markdown_v3(summ, prs))
        done[name] = summ
        print(name, json.dumps({k: summ.get(k) for k in ("analysed_events", "pairs", "with_D",
                                                          "no_label")}, default=str))
    all_summ, prev = {}, {}
    for c in camps["campaign"]:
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
                       ("v3 (amended (2))", "events_v3.parquet")):
            if (d / fn).exists():
                prev[c][nm] = headline(pd.read_parquet(d / fn))
    (res_root / "summary.md").write_text(overview_markdown_v3(all_summ, prev))


if __name__ == "__main__":
    main()
