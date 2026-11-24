"""Amended analysis: event rule v2 (A1) and data quality per pair (A2), Docs/prereg_amendment_1.md.

Everything not named in the amendment is the registered rule and is taken from phantomjam.events
(detection, merging by overlapping windows, dips, D, labels, exclusions, split by whole window).
v1 outputs (Results/events/, Data/processed/<campaign>/events.parquet) are never touched.

Usage:  python -m phantomjam.events_v2 --campaign astazero      (or --all: every campaign passing A2)
Outputs (git-ignored): Data/processed/<campaign>/events_v2.parquet (one row per event x pair),
event_list_v2.parquet, candidates_v2.parquet. Summaries: Results/events_v2/<campaign>/summary.*,
Results/events_v2/data_quality.*, Results/events_v2/summary.md (all campaigns).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.events import (DT, STATUS_ANALYSED, build_cars, detect_slowdowns, leader_series,
                               make_split_of, makridis_comparison, measure_event, n_samples,
                               setting_of_type, stretches, summarise, summary_markdown)

AMENDMENT = "Docs/prereg_amendment_1.md (commit f9df785)"
RULE_V1 = "v1_recovering"
RULE_V2 = "v2_hold"


def load_v2_config(path: str = "Configs/events_v2.toml") -> tuple[dict, dict]:
    """(registered events config, v2 config)."""
    cfg2 = load_config(path)
    return load_config(cfg2["base"]), cfg2


# ---------------------------------------------------------------- A2: data quality per pair
def pair_quality(name: str, camps: dict, pq: dict) -> dict:
    """Per-pair verdicts from the raw-file audit (Results/stats/<campaign>/audit.json)."""
    audit = json.loads(resolve(f"Results/stats/{name}/audit.json").read_text())
    return pair_quality_from_audit(name, audit, pq)


def pair_quality_from_audit(name: str, audit: dict, pq: dict) -> dict:
    """A2 on an audit dict: {"summary": {...}, "files": {name: {"gap_check": {"pair<p>": {"r"}}}}}."""
    s = audit["summary"]
    files, n_pairs, n_pass, n_fail, n_in_excluded = {}, 0, 0, 0, 0
    for fname, f in audit["files"].items():
        rs = {int(k[4:]): g["r"] for k, g in f["gap_check"].items()}
        neg = [p for p, r in rs.items() if r is not None and r < pq["exclude_file_below_r"]]
        passing = sorted(p for p, r in rs.items() if r is not None and r >= pq["min_r"])
        excluded = bool(neg)
        files[fname] = {"r": rs, "excluded_negative_r": excluded, "negative_pairs": neg,
                        "passing_pairs": [] if excluded else passing}
        n_pairs += len(rs)
        if excluded:
            n_in_excluded += len(rs)
        else:
            n_pass += len(passing)
            n_fail += len(rs) - len(passing)
    fails = []
    if pq["require_gap_column"] and not s["has_gap_column"]:
        fails.append("no gap column")
    if pq["require_per_car_speed"] and not s["has_per_car_speed"]:
        fails.append("no per-car speed")
    if s["max_followers_in_a_file"] < pq["min_followers"]:
        fails.append(f"fewer than {pq['min_followers']} follower")
    if not fails and n_pass == 0:
        fails.append(f"no pair with r >= {pq['min_r']}")
    return {"campaign": name, "n_files": len(files),
            "files_excluded_negative_r": sum(f["excluded_negative_r"] for f in files.values()),
            "files_with_a_passing_pair": sum(bool(f["passing_pairs"]) for f in files.values()),
            "pairs": n_pairs, "pairs_passing": n_pass, "pairs_failing_r": n_fail,
            "pairs_in_excluded_files": n_in_excluded,
            "passes": not fails, "fails": fails, "files": files}


# ---------------------------------------------------------------- A1: slowdowns and windows
@dataclass
class SlowdownV2:
    k_fall: int
    k_hit: int
    level: float
    status: str                 # recovering, non_recovering_held, non_recovering_no_hold, truncated
    k_anchor: int | None        # k_rec (recovering) or k_arr (held); window end = anchor + margin
    rule: str | None
    k_rec: int | None = None
    k_arr: int | None = None
    v_min: float = float("nan")
    hold_observed_s: float = float("nan")


def classify(v: np.ndarray, ev: dict, ev2: dict, dt: float = DT) -> list[SlowdownV2]:
    """Registered detection on one unbroken leader stretch, then A1 readings 2, 3 and 5."""
    n_span, n_hold = n_samples(ev2["lowest_span_s"], dt), n_samples(ev2["hold_s"], dt)
    out = []
    for s in detect_slowdowns(v, ev, dt):
        if s.status == "recovering":
            out.append(SlowdownV2(s.k_fall, s.k_hit, s.level, "recovering", s.k_rec, RULE_V1,
                                  k_rec=s.k_rec))
            continue
        if s.status == "truncated":
            out.append(SlowdownV2(s.k_fall, s.k_hit, s.level, "truncated", None, None))
            continue
        seg = v[s.k_fall: s.k_hit + n_span + 1]
        v_min = float(seg.min())
        k_arr = s.k_fall + int(np.flatnonzero(seg <= v_min + ev2["arrive_tol_mps"])[0])
        above = np.flatnonzero(v[k_arr:] > v_min + ev2["hold_tol_mps"])
        held_n = int(above[0]) if above.size else len(v) - k_arr
        sd = SlowdownV2(s.k_fall, s.k_hit, s.level, "", None, None, k_arr=k_arr, v_min=v_min,
                        hold_observed_s=held_n * dt)
        if k_arr + n_hold > len(v) - 1 and held_n >= len(v) - k_arr:
            sd.status = "truncated"                     # the hold cannot be checked to its end
        elif held_n > n_hold:                           # samples k_arr .. k_arr + n_hold all held
            sd.status, sd.k_anchor, sd.rule = "non_recovering_held", k_arr, RULE_V2
        else:
            sd.status = "non_recovering_no_hold"
        out.append(sd)
    return out


@dataclass
class EventV2:
    k_fall: int
    k_hit: int
    level: float
    ws: int
    we: int
    members: list = field(default_factory=list)


def merge_v2(slows: list[SlowdownV2], n_pre: int, margins: dict) -> list[EventV2]:
    """Prereg 3.3 over both kinds of event (A1 reading 6)."""
    out: list[EventV2] = []
    for s in (s for s in slows if s.rule is not None):
        ws, we = s.k_fall - n_pre, s.k_anchor + margins[s.rule]
        if out and ws <= out[-1].we:
            e = out[-1]
            e.we = max(e.we, we)
            e.members.append(s)
        else:
            out.append(EventV2(s.k_fall, s.k_hit, s.level, ws, we, [s]))
    return out


def extract_run_v2(t: np.ndarray, leader_v: np.ndarray, cars: dict, cfg: dict, cfg2: dict,
                   split_of=None, measure=None) -> tuple[list[dict], list[dict], list[dict]]:
    """As phantomjam.events.extract_run, with the v2 event rule. `cars` holds the passing pairs.
    measure: dip/D function with the signature of phantomjam.events.measure_event (default: that
    function, amendment 1). Amendment 2 (phantomjam.events_v3) passes its own."""
    measure = measure or measure_event
    ev, win, ev2 = cfg["event"], cfg["window"], cfg2["event_v2"]
    n_pre = n_samples(win["pre_s"])
    margins = {RULE_V1: n_samples(win["margin_s"]), RULE_V2: n_samples(ev2["margin_s"])}
    all_present = np.ones(len(t), dtype=bool)
    for p in sorted(cars):
        all_present &= cars[p]["present"]
    cand_rows, event_rows, pair_rows = [], [], []
    ok_lead = np.isfinite(leader_v)
    if len(t) > 1:
        ok_lead[1:] &= np.abs(np.diff(t) - DT) < 1e-6
    for s0, s1 in stretches(ok_lead):
        v1 = leader_v[s0:s1]
        sl = classify(v1, ev, ev2)
        tt = lambda k: t[s0 + k] if k is not None else np.nan  # noqa: E731
        for s in sl:
            cand_rows.append({"t_fall": tt(s.k_fall), "t_hit": tt(s.k_hit), "t_rec": tt(s.k_rec),
                              "t_arr": tt(s.k_arr), "level": s.level, "v_min": s.v_min,
                              "hold_observed_s": s.hold_observed_s, "slowdown_status": s.status,
                              "window_rule": s.rule})
        for e in merge_v2(sl, n_pre, margins):
            ws, we = e.ws, e.we
            last = e.members[-1]
            rules = [m.rule for m in e.members]
            row = {"k_fall": s0 + e.k_fall, "t_fall": t[s0 + e.k_fall], "t_hit": t[s0 + e.k_hit],
                   "t_rec": tt(last.k_rec), "t_arr": tt(last.k_arr), "leader_level": e.level,
                   "n_merged": len(e.members),
                   "window_rule": rules[0] if len(set(rules)) == 1 else "mixed",
                   "member_rules": ",".join(rules),
                   "window_start": t[s0 + ws] if s0 + ws >= 0 else np.nan,
                   "window_end": t[s0 + we] if s0 + we < len(t) else np.nan,
                   "window_s": (we - ws) * DT}
            if ws < 0 or we >= len(v1):
                row["status"] = "truncated"
            elif not all_present[s0 + ws: s0 + we + 1].all():
                row["status"] = "needs_dropped_sample"
            else:
                split = split_of(row["window_start"], row["window_end"]) if split_of else "none"
                row["split"] = split
                row["status"] = "split_boundary" if split == "excluded_boundary" else STATUS_ANALYSED
            row.setdefault("split", None)
            if row["status"] == STATUS_ANALYSED:
                a0, kf, a1 = s0 + ws, s0 + e.k_fall, s0 + we + 1
                extra, prows = measure(t, leader_v, cars, a0, kf, a1, cfg)
                row.update(extra)
                row["t_leader_min"] = float(t[kf + int(np.argmin(leader_v[kf:a1]))])
                pair_rows += [{**r, "_event": len(event_rows)} for r in prows]
            event_rows.append(row)
    return cand_rows, event_rows, pair_rows


# ---------------------------------------------------------------- campaigns
def run_campaign_v2(name: str, camps: dict, cfg: dict, cfg2: dict, split_cfg: dict | None,
                    quality: dict, measure_for=None):
    """measure_for: None (amendment 1), or a function lead_pos -> measure (see extract_run_v2)."""
    c = camps["campaign"][name]
    pairs = pd.read_parquet(resolve(c["pairs"]))
    by_file = {str(f): g for f, g in pairs.groupby("file", observed=True, sort=False)}
    audit_meta = json.loads(resolve(f"Results/stats/{name}/audit.json").read_text())["files"]
    cands, events, pair_rows = [], [], []
    for fname, q in quality["files"].items():
        if not q["passing_pairs"]:
            continue
        pf = by_file.get(fname, pairs.iloc[:0])
        t, v1, lead_pos = leader_series(c, fname)
        if len(pf):
            run_id, date = str(pf["run_id"].iloc[0]), str(pf["date"].iloc[0])
        else:                                  # no pair-table row survived the cleaning rules
            date = str(audit_meta[fname]["meta"]["date"])
            run_id = f"{date}_{fname.rsplit('.', 1)[0]}"
        cars = build_cars(pf, t, lead_pos, positions=set(q["passing_pairs"]))
        for p in q["passing_pairs"]:           # a passing pair with no kept rows is never present
            if p > lead_pos and p not in cars:
                cars[p] = {"v": np.full(len(t), np.nan), "v_lead": np.full(len(t), np.nan),
                           "gap": np.full(len(t), np.nan), "present": np.zeros(len(t), bool),
                           "type": np.full(len(t), None, dtype=object),
                           "follower_vehicle": "?", "leader_vehicle": "?"}
        cr, er, prs = extract_run_v2(t, v1, cars, cfg, cfg2, make_split_of(run_id, pf, split_cfg),
                                     measure=measure_for(lead_pos) if measure_for else None)
        base = {"campaign": name, "run_id": run_id, "file": fname, "date": date}
        cands += [{**base, **r} for r in cr]
        offset = len(events)
        for j, r in enumerate(er):
            events.append({**base, "event_id": f"{run_id}_v2e{j + 1:03d}",
                           "pairs_analysed": ",".join(map(str, sorted(cars))), **r})
        for r in prs:
            e = events[offset + r.pop("_event")]
            p = r["position"]
            pair_rows.append({**base, "event_id": e["event_id"], "split": e["split"],
                              "t_fall": e["t_fall"], "t_rec": e["t_rec"], "t_arr": e["t_arr"],
                              "window_rule": e["window_rule"],
                              "window_start": e["window_start"], "window_end": e["window_end"],
                              "n_merged": e["n_merged"], "leader_depth": e["leader_depth"],
                              "follower_vehicle": cars[p]["follower_vehicle"],
                              "leader_vehicle": cars[p]["leader_vehicle"],
                              "vehicle": cars[p]["follower_vehicle"],
                              "setting": setting_of_type(r["controller_type"]), **r})
    cands, events, prs = pd.DataFrame(cands), pd.DataFrame(events), pd.DataFrame(pair_rows)
    if len(prs):
        prs.insert(prs.columns.get_loc("event_id") + 1, "unit_id", scoring_units(prs))
    return cands, events, prs


def scoring_units(prs: pd.DataFrame) -> pd.Series:
    """Prereg 4.6: an event whose labelled pairs differ in controller type becomes one scoring unit
    per type (event_id + "_" + type); otherwise the unit is the event."""
    typed = prs[prs["controller_type"] != "mixed"]
    n_types = typed.groupby("event_id")["controller_type"].nunique()
    multi = set(n_types[n_types > 1].index)
    return pd.Series([f"{e}_{c}" if e in multi else e
                      for e, c in zip(prs["event_id"], prs["controller_type"])], index=prs.index)


def family(ctype: str) -> str:
    return "ACC" if ctype.startswith("ACC") else ctype


# ---------------------------------------------------------------- summaries
def by_type_setting(prs: pd.DataFrame, thresholds: list[float]) -> list[dict]:
    """Units, pairs and labels per controller family, headway setting and split."""
    if not len(prs):
        return []
    d = prs.assign(family=prs["controller_type"].map(family))
    out = []
    for (fam, setting, split), g in d.groupby(["family", "setting", "split"], sort=True):
        r = {"family": fam, "setting": setting, "split": split,
             "controller_types": ",".join(sorted(g["controller_type"].unique())),
             "units": int(g["unit_id"].nunique()), "events": int(g["event_id"].nunique()),
             "pairs": int(len(g)), "with_D": int(g["D"].notna().sum()),
             "scored": int((g["scored"] & g["D"].notna()).sum())}
        gd = g[g["D"].notna()]
        for thr in thresholds:
            col = f"label_{int(round(thr * 100))}"
            r[str(thr)] = {"grows": int((gd[col] == 1).sum()), "dies": int((gd[col] == 0).sum()),
                           "dead_band": int(gd[col].isna().sum())}
        k = gd[~gd["foll_min_in_last_5s"]]
        r["1.05_excl_last5"] = {"grows": int((k["label_105"] == 1).sum()),
                                "dies": int((k["label_105"] == 0).sum()),
                                "dead_band": int(k["label_105"].isna().sum())}
        r["foll_min_in_last_5s"] = int(gd["foll_min_in_last_5s"].sum())
        out.append(r)
    return out


def summarise_v2(name: str, cands, events, prs, cfg: dict, quality: dict) -> dict:
    summ = summarise(name, cands, events, prs, cfg) if len(events) else {
        "campaign": name, "slowdowns": cands["slowdown_status"].value_counts().to_dict()
        if len(cands) else {}, "events_after_merge": 0, "events_by_status": {},
        "merged": {"events_with_merge": 0, "slowdowns_absorbed": 0, "longest_window_s": None,
                   "longest_window_event": None}, "analysed_events": 0, "pairs": 0}
    summ["analysis"] = f"amended analysis ({AMENDMENT})"
    summ["data_quality"] = {k: v for k, v in quality.items() if k != "files"}
    an = events[events["status"] == STATUS_ANALYSED] if len(events) else events
    summ["analysed_by_window_rule"] = (an["window_rule"].value_counts().to_dict()
                                       if len(an) else {})
    if len(prs):
        summ["mixed_type_events"] = int((prs.groupby("event_id")["unit_id"].nunique() > 1).sum())
        summ["scoring_units"] = int(prs["unit_id"].nunique())
        summ["by_type_setting"] = by_type_setting(prs, cfg["labels"]["thresholds"])
        summ["pairs_by_window_rule"] = prs["window_rule"].value_counts().to_dict()
    return summ


def summary_markdown_v2(summ: dict, prs: pd.DataFrame) -> str:
    name = summ["campaign"]
    body = [x.replace("Events after merging recovering slowdowns",
                      "Events after merging (recovering and held slowdowns)")
            for x in summary_markdown(summ, prs).split("\n")]
    head = [f"# Event extraction summary: {name} (amended analysis)", "",
            f"**Amended analysis**, under {AMENDMENT} (A1 event rule v2, A2 data quality per pair). "
            "The registered analysis under `Docs/prereg.md` is in `Results/events/` and is unchanged. "
            f"Produced by `python -m phantomjam.events_v2`. Data: "
            f"`Data/processed/{name}/events_v2.parquet` (git-ignored).", ""]
    q = summ["data_quality"]
    head += ["## Data quality per pair (A2)", "", "| Count | n |", "| --- | --- |",
             f"| Files | {q['n_files']} |",
             f"| Files excluded whole (a pair with r < 0) | {q['files_excluded_negative_r']} |",
             f"| Files with at least one passing pair | {q['files_with_a_passing_pair']} |",
             f"| Pairs (file x direct pair) | {q['pairs']} |",
             f"| Pairs passing (r >= 0.99, file not excluded) | {q['pairs_passing']} |",
             f"| Pairs failing r >= 0.99 | {q['pairs_failing_r']} |",
             f"| Pairs in excluded files | {q['pairs_in_excluded_files']} |", ""]
    if summ.get("analysed_by_window_rule"):
        head += ["## Window rule of analysed events (A1)", "", "| Window rule | Events |",
                 "| --- | --- |"]
        head += [f"| {k} | {v} |" for k, v in summ["analysed_by_window_rule"].items()]
        head += ["", f"Mixed-type events split into scoring units: {summ.get('mixed_type_events', 0)}"
                 f"; scoring units: {summ.get('scoring_units', 0)}.", ""]
    rows = summ.get("by_type_setting", [])
    if rows:
        head += ["## Counts per controller type and headway setting", "",
                 "Pairs with D; grows / dies / dead band at each threshold. Last two columns: "
                 "pairs whose follower minimum falls in the last 5 s of the window, and the 1.05 "
                 "labels with those pairs excluded (prereg 4.3).", "",
                 "| Type | Setting | Split | Units | Pairs | With D | 1.05 | 1.02 | 1.00 | "
                 "Min in last 5 s | 1.05 without them |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            cells = [f"{r[t]['grows']} / {r[t]['dies']} / {r[t]['dead_band']}"
                     for t in ("1.05", "1.02", "1.0", "1.05_excl_last5")]
            head.append(f"| {r['family']} | {r['setting']} | {r['split']} | {r['units']} | "
                        f"{r['pairs']} | {r['with_D']} | " + " | ".join(cells[:3])
                        + f" | {r['foll_min_in_last_5s']} | {cells[3]} |")
        head.append("")
    # drop v1's two header paragraphs and keep the rest
    i = body.index("## Leader slowdowns and events")
    return "\n".join(head + body[i:])


def overview_markdown(all_summ: dict, quality: dict) -> str:
    L = ["# Amended analysis: events v2 over all campaigns", "",
         f"**Amended analysis** under {AMENDMENT}. The registered analysis is `Results/events/`.", "",
         "## Data quality per pair (A2)", "",
         "| Campaign | Files | Files excluded (r < 0) | Pairs | Passing | Verdict |",
         "| --- | --- | --- | --- | --- | --- |"]
    for c, q in quality.items():
        L.append(f"| {c} | {q['n_files']} | {q['files_excluded_negative_r']} | {q['pairs']} | "
                 f"{q['pairs_passing']} | {'passes' if q['passes'] else 'excluded: ' + '; '.join(q['fails'])} |")
    L += ["", "## Events per campaign", "",
          "| Campaign | Slowdowns | Recovering | Held (v2) | No hold | Truncated | Analysed events | Pairs | With D |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        sd = s["slowdowns"]
        L.append(f"| {c} | {sum(sd.values())} | {sd.get('recovering', 0)} | "
                 f"{sd.get('non_recovering_held', 0)} | {sd.get('non_recovering_no_hold', 0)} | "
                 f"{sd.get('truncated', 0)} | {s['analysed_events']} | {s['pairs']} | "
                 f"{s.get('with_D', 0)} |")
    L += ["", "## Labels per campaign, controller type and headway setting", "",
          "Pairs with D; grows / dies / dead band. Splits pooled (AstaZero per split in its own "
          "summary; every event of another campaign is test).", "",
          "| Campaign | Type | Setting | Units | Pairs with D | 1.05 | 1.02 | 1.00 | "
          "Min in last 5 s | 1.05 without them |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, s in all_summ.items():
        rows = pd.DataFrame(s.get("by_type_setting", []))
        if not len(rows):
            continue
        for (fam, st), g in rows.groupby(["family", "setting"], sort=True):
            cells = []
            for t in ("1.05", "1.02", "1.0", "1.05_excl_last5"):
                tot = {k: sum(r[k] for r in g[t]) for k in ("grows", "dies", "dead_band")}
                cells.append(f"{tot['grows']} / {tot['dies']} / {tot['dead_band']}")
            L.append(f"| {c} | {fam} | {st} | {int(g['units'].sum())} | {int(g['with_D'].sum())} | "
                     + " | ".join(cells[:3]) + f" | {int(g['foll_min_in_last_5s'].sum())} | "
                     + cells[3] + " |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every campaign that passes A2")
    ap.add_argument("--config", default="Configs/events_v2.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    ap.add_argument("--split", default="Configs/splits/by_run_time_blocks.toml")
    args = ap.parse_args(argv)
    cfg, cfg2 = load_v2_config(args.config)
    camps = load_config(args.campaigns)
    res_root = resolve("Results/events_v2")
    res_root.mkdir(parents=True, exist_ok=True)
    quality = {c: pair_quality(c, camps, cfg2["pair_quality"]) for c in camps["campaign"]}
    (res_root / "data_quality.json").write_text(json.dumps(quality, indent=1, default=str))
    names = ([c for c, q in quality.items() if q["passes"]] if args.all else args.campaign)
    done = {}
    for name in names:
        if not quality[name]["passes"]:
            print(f"{name}: fails A2 ({'; '.join(quality[name]['fails'])}), skipped")
            continue
        split_cfg = load_config(args.split) if name == "astazero" else None
        cands, events, prs = run_campaign_v2(name, camps, cfg, cfg2, split_cfg, quality[name])
        out_dir = resolve(f"Data/processed/{name}")
        prs.to_parquet(out_dir / "events_v2.parquet", index=False)
        events.to_parquet(out_dir / "event_list_v2.parquet", index=False)
        cands.to_parquet(out_dir / "candidates_v2.parquet", index=False)
        res = res_root / name
        res.mkdir(parents=True, exist_ok=True)
        summ = summarise_v2(name, cands, events, prs, cfg, quality[name])
        if name == "astazero" and len(prs):
            summ["makridis_comparison"] = makridis_comparison(events, prs, cfg)
        (res / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        (res / "summary.md").write_text(summary_markdown_v2(summ, prs))
        done[name] = summ
        print(name, json.dumps({k: summ.get(k) for k in ("slowdowns", "events_by_status",
                                                          "analysed_events", "pairs")}, default=str))
    # overview over every campaign with a summary on disk
    all_summ = {}
    for c in camps["campaign"]:
        f = res_root / c / "summary.json"
        if c in done:
            all_summ[c] = done[c]
        elif f.exists():
            all_summ[c] = json.loads(f.read_text())
    (res_root / "summary.md").write_text(overview_markdown(all_summ, quality))


if __name__ == "__main__":
    main()
