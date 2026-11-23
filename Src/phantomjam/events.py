"""Events, dips, depth ratios D and labels, exactly as Docs/prereg.md (sections 3 to 5 and 9) says.

Thresholds: Configs/events.toml. The core works on arrays for one file (extract_run), so the tests can
feed it synthetic platoons. run_campaign() applies it to every file of a campaign's pair table.

Usage:  python -m phantomjam.events --campaign astazero
Outputs (git-ignored): Data/processed/<campaign>/events.parquet (one row per event x pair) and
candidates.parquet (every leader slowdown with its status). Summaries: Results/events/<campaign>/.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from phantomjam.config import load_config, resolve

DT = 0.1
STATUS_ANALYSED = "analysed"


def n_samples(seconds: float, dt: float = DT) -> int:
    return int(round(seconds / dt))


# ---------------------------------------------------------------- leader slowdowns
@dataclass
class Slowdown:
    k_fall: int
    k_hit: int
    k_rec: int | None          # None: non-recovering or truncated
    level: float               # leader start level L(k_fall)
    status: str                # "recovering", "non_recovering", "truncated"


def detect_slowdowns(v: np.ndarray, ev: dict, dt: float = DT) -> list[Slowdown]:
    """Option A on one unbroken leader series (prereg 3.2)."""
    n = len(v)
    n_pre, n_fall = n_samples(ev["start_window_s"], dt), n_samples(ev["fall_within_s"], dt)
    n_rec = n_samples(ev["recover_within_s"], dt)
    if n <= n_pre + 1:
        return []
    cs = np.concatenate([[0.0], np.cumsum(v)])
    level = np.full(n, np.nan)
    level[n_pre:] = (cs[n_pre:n] - cs[: n - n_pre]) / n_pre          # mean of v[k-n_pre:k]
    padded = np.concatenate([v, np.full(n_fall, np.inf)])
    fut_min = np.full(n, np.inf)
    fut_min[: n - 1] = sliding_window_view(padded[1:], n_fall).min(axis=1)[: n - 1]  # v[k+1:k+1+n_fall]
    qualifies = fut_min <= level - ev["fall_mps"]                      # NaN level -> False
    out, k = [], n_pre
    while True:
        cand = np.flatnonzero(qualifies[k:])
        if cand.size == 0:
            break
        k_fall = k + int(cand[0])
        L = float(level[k_fall])
        ahead = v[k_fall + 1: k_fall + 1 + n_fall]
        k_hit = k_fall + 1 + int(np.flatnonzero(ahead <= L - ev["fall_mps"])[0])
        after = v[k_hit + 1: k_hit + 1 + n_rec]
        rec = np.flatnonzero(after >= L - ev["recover_tol_mps"])
        if rec.size:
            k_rec = k_hit + 1 + int(rec[0])
            out.append(Slowdown(k_fall, k_hit, k_rec, L, "recovering"))
            k = k_rec
        elif k_hit + n_rec <= n - 1:
            out.append(Slowdown(k_fall, k_hit, None, L, "non_recovering"))
            k = k_hit + n_rec
        else:
            out.append(Slowdown(k_fall, k_hit, None, L, "truncated"))
            break
        if k >= n:
            break
    return out


@dataclass
class Event:
    k_fall: int
    k_hit: int
    k_rec: int
    level: float
    n_merged: int
    members: list = field(default_factory=list)

    def window(self, n_pre: int, n_margin: int) -> tuple[int, int]:
        """Inclusive sample range [k_fall - n_pre, k_rec + n_margin]."""
        return self.k_fall - n_pre, self.k_rec + n_margin


def merge_events(slowdowns: list[Slowdown], n_pre: int, n_margin: int) -> list[Event]:
    """Recovering slowdowns whose windows overlap become one event (prereg 3.3)."""
    out: list[Event] = []
    for s in (s for s in slowdowns if s.status == "recovering"):
        ws = s.k_fall - n_pre
        if out and ws <= out[-1].window(n_pre, n_margin)[1]:
            e = out[-1]
            e.k_rec, e.n_merged = s.k_rec, e.n_merged + 1
            e.members.append(s)
        else:
            out.append(Event(s.k_fall, s.k_hit, s.k_rec, s.level, 1, [s]))
    return out


# ---------------------------------------------------------------- one file
def stretches(present: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], present.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def label(D: float, thr: float) -> float:
    if not np.isfinite(D):
        return np.nan
    if D > thr:
        return 1.0
    if D < 2.0 - thr:
        return 0.0
    return np.nan


def extract_run(t: np.ndarray, leader_v: np.ndarray, cars: dict, cfg: dict,
                split_of=None) -> tuple[list[dict], list[dict], list[dict]]:
    """Events of one file.

    t:        sample times (regular 0.1 s grid of the file)
    leader_v: platoon leader speed on that grid (NaN where missing)
    cars:     {position p >= 2: {"v": follower speed, "v_lead": direct-leader speed, "gap": gap,
               "present": bool (row in the pair table), "type": controller type per sample}}
              (arrays on the same grid; values where present is False are ignored)
    split_of: function (t_window_start, t_window_end) -> split label or "excluded_boundary";
              None -> "none"
    Returns (candidate rows, event rows, pair rows).
    """
    ev, win = cfg["event"], cfg["window"]
    n_pre, n_margin = n_samples(win["pre_s"]), n_samples(win["margin_s"])
    all_present = np.ones(len(t), dtype=bool)
    for p in sorted(cars):
        all_present &= cars[p]["present"]
    cand_rows, event_rows, pair_rows = [], [], []
    ok_lead = np.isfinite(leader_v)
    if len(t) > 1:
        ok_lead[1:] &= np.abs(np.diff(t) - DT) < 1e-6   # a time break starts a new stretch
    for s0, s1 in stretches(ok_lead):
        v1 = leader_v[s0:s1]
        sl = detect_slowdowns(v1, ev)
        for s in sl:
            cand_rows.append({"t_fall": t[s0 + s.k_fall], "t_hit": t[s0 + s.k_hit],
                              "t_rec": t[s0 + s.k_rec] if s.k_rec is not None else np.nan,
                              "level": s.level, "slowdown_status": s.status})
        for e in merge_events(sl, n_pre, n_margin):
            ws, we = e.window(n_pre, n_margin)
            row = {"k_fall": s0 + e.k_fall, "t_fall": t[s0 + e.k_fall], "t_hit": t[s0 + e.k_hit],
                   "t_rec": t[s0 + e.k_rec], "leader_level": e.level, "n_merged": e.n_merged,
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
                a0, kf, a1 = s0 + ws, s0 + e.k_fall, s0 + we + 1       # pre = [a0, kf), dip = [kf, a1)
                extra, prows = measure_event(t, leader_v, cars, a0, kf, a1, cfg)
                row.update(extra)
                pair_rows += [{**r, "_event": len(event_rows)} for r in prows]
            event_rows.append(row)
    return cand_rows, event_rows, pair_rows


def measure_event(t: np.ndarray, leader_v: np.ndarray, cars: dict, a0: int, kf: int, a1: int,
                  cfg: dict) -> tuple[dict, list[dict]]:
    """Dips, D, labels and side measures of one analysed event (prereg 4.1 to 4.5).

    Absolute sample indices: start-level window [a0, kf), dip window [kf, a1). Returns the event's
    leader columns and one row per follower position in `cars`.
    """
    pr, lab = cfg["pair"], cfg["labels"]
    n_last = n_samples(pr["min_in_last_s"])
    lead_pre = leader_v[a0:kf]
    lead_dip = leader_v[kf:a1]
    extra = {"leader_depth": float(lead_pre.mean() - lead_dip.min()),
             "leader_min": float(lead_dip.min())}
    mk_ref = float(lead_pre.max())
    rows = []
    for p in sorted(cars):
        c = cars[p]
        pre_f, dip_f = c["v"][a0:kf], c["v"][kf:a1]
        pre_l, dip_l = c["v_lead"][a0:kf], c["v_lead"][kf:a1]
        st_f, st_l = float(pre_f.mean()), float(pre_l.mean())
        dep_f, dep_l = st_f - float(dip_f.min()), st_l - float(dip_l.min())
        types = pd.unique(c["type"][a0:a1])
        reason = None
        if len(types) > 1:
            reason = "controller_change"
        elif dep_l < pr["min_leader_depth_mps"]:
            reason = "leader_dip_below_floor"
        D = dep_f / dep_l if reason is None else np.nan
        v_pre = float(pre_f.mean())
        gap_pre = c["gap"][a0:kf]
        scored = reason is None and v_pre >= pr["min_prefall_speed_mps"]
        k_min = int(np.argmin(dip_f))
        linf_f = float(np.abs(dip_f - st_f).max())
        linf_l = float(np.abs(dip_l - st_l).max())
        prow = {
            "position": p, "pair_id": p,
            "controller_type": str(types[0]) if len(types) == 1 else "mixed",
            "lead_start": st_l, "lead_min": float(dip_l.min()), "lead_depth": dep_l,
            "foll_start": st_f, "foll_min": float(dip_f.min()), "foll_depth": dep_f,
            "t_foll_min": float(t[kf + k_min]),
            "D": D, "no_label_reason": reason, "scored": bool(scored),
            "foll_recovered": bool(dip_f[-1] >= st_f - pr["non_recovered_tol_mps"]),
            "foll_min_in_last_5s": bool(k_min >= len(dip_f) - n_last),
            "v_prefall": v_pre,
            "h_prefall": float(np.mean(gap_pre / np.maximum(pre_f, 1e-6))),
            "makridis_foll": mk_ref - float(dip_f.min()),
            "makridis_lead": mk_ref - float(dip_l.min()),
            "ciuffo_linf_foll": linf_f, "ciuffo_linf_lead": linf_l,
            "ciuffo_ratio": linf_f / linf_l if linf_l > 0 else np.nan,
        }
        prow["makridis_grows"] = bool(prow["makridis_foll"] > prow["makridis_lead"])
        for thr in lab["thresholds"]:
            prow[f"label_{int(round(thr * 100))}"] = label(D, thr)
        prim = prow[f"label_{int(round(lab['primary'] * 100))}"]
        prow["label"] = prim if scored else np.nan
        rows.append(prow)
    return extra, rows


# ---------------------------------------------------------------- campaigns
def time_block_cut(pairs_run: pd.DataFrame, fraction: float) -> float:
    """Same cut as phantomjam.splits.time_block_labels."""
    t0, t1 = pairs_run["t"].min(), pairs_run["t"].max()
    return t0 + (1.0 - fraction) * (t1 - t0)


def make_split_of(run_id: str, pairs_run: pd.DataFrame, split_cfg: dict | None):
    """By whole window (prereg section 5). None split config: every event is test."""
    if split_cfg is None:
        return lambda ws, we: "test"
    if run_id in split_cfg.get("test", []):
        return lambda ws, we: "test"
    if run_id in split_cfg.get("val", []):
        return lambda ws, we: "val"
    tb = split_cfg.get("time_blocks", {})
    if run_id in tb.get("runs", []):
        cut = time_block_cut(pairs_run, tb["test_fraction"])
        buf = tb["buffer_s"]

        def f(ws, we):
            if we <= cut - buf + 1e-9:
                return "train"
            if ws >= cut - 1e-9:
                return "test"
            return "excluded_boundary"
        return f
    return lambda ws, we: "train"


def setting_of_type(ctype: str) -> str:
    return ctype.split("-", 1)[1] if ctype.startswith("ACC-") else "none"


def leader_series(campaign_cfg: dict, file_name: str):
    """(t, platoon-leader speed, leader position) from the raw file."""
    path = resolve(campaign_cfg["raw_dir"]) / file_name
    if campaign_cfg["loader"] == "astazero":
        from phantomjam.load_openacc import read_platoon
        _, df = read_platoon(path)
    else:
        from phantomjam.load_campaign import read_generic
        _, df = read_generic(path)
    first = min(int(c[5:]) for c in df.columns if c.startswith("Speed") and c[5:].isdigit())
    return df["Time"].to_numpy(), df[f"Speed{first}"].to_numpy(float), first


def build_cars(pf: pd.DataFrame, t: np.ndarray, lead_pos: int, positions=None) -> dict:
    """Per-follower arrays on the file's time grid from one file's pair-table rows.
    positions: if given, only these follower positions are kept."""
    idx = {round(x, 1): i for i, x in enumerate(np.round(t, 1))}
    cars = {}
    for p, g in pf.groupby("position", observed=True):
        if int(p) <= lead_pos or (positions is not None and int(p) not in positions):
            continue
        ii = np.array([idx[round(x, 1)] for x in g["t"].to_numpy()])
        arr = {k: np.full(len(t), np.nan) for k in ("v", "v_lead", "gap")}
        for k in arr:
            arr[k][ii] = g[k].to_numpy()
        pres = np.zeros(len(t), dtype=bool)
        pres[ii] = True
        typ = np.full(len(t), None, dtype=object)
        typ[ii] = g["controller_type"].astype(str).to_numpy()
        cars[int(p)] = {**arr, "present": pres, "type": typ,
                        "follower_vehicle": str(g["follower_vehicle"].iloc[0]),
                        "leader_vehicle": str(g["leader_vehicle"].iloc[0])}
    return cars


def run_campaign(name: str, camps: dict, ecfg: dict, split_cfg: dict | None):
    c = camps["campaign"][name]
    pairs = pd.read_parquet(resolve(c["pairs"]))
    cands, events, pair_rows = [], [], []
    for fname, pf in pairs.groupby("file", observed=True, sort=False):
        t, v1, lead_pos = leader_series(c, str(fname))
        run_id = str(pf["run_id"].iloc[0])
        cars = build_cars(pf, t, lead_pos)
        # positions of the platoon in this file: every follower position with pair columns
        cr, er, prs = extract_run(t, v1, cars, ecfg, make_split_of(run_id, pf, split_cfg))
        base = {"campaign": name, "run_id": run_id, "file": str(fname),
                "date": str(pf["date"].iloc[0])}
        for r in cr:
            cands.append({**base, **r})
        offset = len(events)
        for j, r in enumerate(er):
            events.append({**base, "event_id": f"{run_id}_e{j + 1:03d}", **r})
        for r in prs:
            e = events[offset + r.pop("_event")]
            p = r["position"]
            pair_rows.append({"campaign": name, "run_id": run_id, "file": str(fname),
                              "date": base["date"], "event_id": e["event_id"],
                              "split": e["split"], "t_fall": e["t_fall"], "t_rec": e["t_rec"],
                              "window_start": e["window_start"], "window_end": e["window_end"],
                              "n_merged": e["n_merged"], "leader_depth": e["leader_depth"],
                              "follower_vehicle": cars[p]["follower_vehicle"],
                              "leader_vehicle": cars[p]["leader_vehicle"],
                              "vehicle": cars[p]["follower_vehicle"],
                              "setting": setting_of_type(r["controller_type"]), **r})
    return pd.DataFrame(cands), pd.DataFrame(events), pd.DataFrame(pair_rows)


# ---------------------------------------------------------------- summaries
def summarise(name: str, cands: pd.DataFrame, events: pd.DataFrame, prs: pd.DataFrame,
              ecfg: dict) -> dict:
    thr = ecfg["labels"]["thresholds"]
    st = ecfg["small_type"]
    an = events[events["status"] == STATUS_ANALYSED]
    out = {
        "campaign": name,
        "slowdowns": cands["slowdown_status"].value_counts().to_dict() if len(cands) else {},
        "events_after_merge": int(len(events)),
        "events_by_status": events["status"].value_counts().to_dict() if len(events) else {},
        "merged": {"events_with_merge": int((events["n_merged"] > 1).sum()) if len(events) else 0,
                   "slowdowns_absorbed": int((events["n_merged"] - 1).sum()) if len(events) else 0,
                   "longest_window_s": float(events["window_s"].max()) if len(events) else None,
                   "longest_window_event": (events.loc[events["window_s"].idxmax(), "event_id"]
                                            if len(events) else None)},
        "analysed_events": int(len(an)),
        "pairs": int(len(prs)),
    }
    if not len(prs):
        return out
    out["no_label"] = prs["no_label_reason"].value_counts().to_dict()
    out["no_label_by_position"] = (prs[prs["no_label_reason"].notna()]
                                   .groupby(["no_label_reason", "position"]).size()
                                   .rename("n").reset_index().to_dict("records"))
    out["with_D"] = int(prs["D"].notna().sum())
    out["not_scored_prefall_below_2"] = int((prs["D"].notna() & ~prs["scored"]).sum())
    out["foll_not_recovered"] = int((~prs["foll_recovered"]).sum())
    out["foll_min_in_last_5s"] = int(prs["foll_min_in_last_5s"].sum())
    out["events_by_type_split"] = (an.merge(prs[["event_id", "controller_type"]].drop_duplicates(
        "event_id"), on="event_id").groupby(["controller_type", "split"]).size()
        .rename("n").reset_index().to_dict("records"))
    out["pairs_by_type_position_split"] = (prs.groupby(["controller_type", "position", "split"])
                                           .size().rename("n").reset_index().to_dict("records"))
    lab = {}
    for t in thr:
        col = f"label_{int(round(t * 100))}"
        d = prs[prs["D"].notna()]
        g = d.assign(cls=d[col].map({1.0: "grows", 0.0: "dies"}).fillna("dead_band"))
        lab[str(t)] = {
            "overall": g["cls"].value_counts().to_dict(),
            "by_type_split": g.groupby(["controller_type", "split", "cls"]).size().rename("n")
            .reset_index().to_dict("records"),
            "by_position": g.groupby(["position", "cls"]).size().rename("n").reset_index()
            .to_dict("records"),
        }
    out["labels"] = lab
    # small-type rule on the test set, primary label, scored pairs
    test = prs[(prs["split"] == "test") & prs["scored"] & prs["label"].notna()]
    rule = {}
    for ctype in sorted(prs["controller_type"].unique()):
        d = test[test["controller_type"] == ctype]
        g, dd = d[d["label"] == 1], d[d["label"] == 0]
        r = {"grow_pairs": int(len(g)), "die_pairs": int(len(dd)),
             "grow_events": int(g["event_id"].nunique()), "die_events": int(dd["event_id"].nunique())}
        r["judged"] = bool(r["grow_pairs"] >= st["min_pairs_per_class"]
                           and r["die_pairs"] >= st["min_pairs_per_class"]
                           and r["grow_events"] >= st["min_events_per_class"]
                           and r["die_events"] >= st["min_events_per_class"])
        r["wide_interval"] = bool(r["judged"] and min(r["grow_pairs"], r["die_pairs"])
                                  < st["wide_interval_below"])
        rule[ctype] = r
    out["small_type_rule_test"] = rule
    return out


def makridis_comparison(events: pd.DataFrame, prs: pd.DataFrame, ecfg: dict) -> dict:
    mk = ecfg["makridis"]
    d = prs[prs["D"].notna()]
    full = d.groupby("event_id")["position"].nunique()
    full_ids = full[full == 4].index
    out = {"reference": mk, "analysed_events": int((events["status"] == STATUS_ANALYSED).sum())}
    for name, sub in (("all_pairs_with_D", d), ("events_with_all_four_pairs", d[d["event_id"]
                                                                               .isin(full_ids)])):
        r = {"events": int(sub["event_id"].nunique()), "pairs": int(len(sub))}
        for crit, col in (("D_gt_1", sub["D"] > 1.0), ("eq6", sub["makridis_grows"])):
            r[crit] = {"growing_by_position": {int(p): int(col[sub["position"] == p].sum())
                                               for p in (2, 3, 4, 5)},
                       "growing_pairs": int(col.sum())}
        out[name] = r
        acc = sub[sub["controller_type"].str.startswith("ACC")]
        r_acc = {"events": int(acc["event_id"].nunique()), "pairs": int(len(acc))}
        for crit, col in (("D_gt_1", acc["D"] > 1.0), ("eq6", acc["makridis_grows"])):
            r_acc[crit] = {"growing_by_position": {int(p): int(col[acc["position"] == p].sum())
                                                   for p in (2, 3, 4, 5)},
                           "growing_pairs": int(col.sum())}
        out[name + "_acc_only"] = r_acc
    return out


def summary_markdown(summ: dict, prs: pd.DataFrame) -> str:
    """Human-readable version of summary.json."""
    L = [f"# Event extraction summary: {summ['campaign']}", "",
         "Produced by `python -m phantomjam.events` under `Docs/prereg.md`. Data: "
         f"`Data/processed/{summ['campaign']}/events.parquet` (git-ignored).", "",
         "## Leader slowdowns and events", "",
         "| Count | n |", "| --- | --- |"]
    for k, v in summ["slowdowns"].items():
        L.append(f"| Slowdowns: {k} | {v} |")
    L.append(f"| Events after merging recovering slowdowns | {summ['events_after_merge']} |")
    m = summ["merged"]
    L.append(f"| Events formed by merging (slowdowns absorbed) | {m['events_with_merge']} "
             f"({m['slowdowns_absorbed']}) |")
    L.append(f"| Longest event window (s) | {m['longest_window_s']} ({m['longest_window_event']}) |")
    for k, v in summ["events_by_status"].items():
        L.append(f"| Events: {k} | {v} |")
    L.append(f"| **Analysed events** | **{summ['analysed_events']}** |")
    L.append(f"| Pairs in analysed events | {summ['pairs']} |")
    if not summ["pairs"]:
        return "\n".join(L) + "\n"
    L += ["", "## Pair exclusions and flags", "", "| Count | n |", "| --- | --- |"]
    for k, v in summ.get("no_label", {}).items():
        L.append(f"| No D or label: {k} | {v} |")
    for r in summ.get("no_label_by_position", []):
        L.append(f"| ... {r['no_label_reason']}, position {r['position']} | {r['n']} |")
    L.append(f"| Pairs with D | {summ['with_D']} |")
    L.append(f"| Not scored: follower pre-fall speed below 2 m/s | {summ['not_scored_prefall_below_2']} |")
    L.append(f"| Follower not back within 1 m/s by window end | {summ['foll_not_recovered']} |")
    L.append(f"| Follower minimum in the last 5 s of the window | {summ['foll_min_in_last_5s']} |")
    L += ["", "## Events per controller type and split", "", "| Type | Split | Events |",
          "| --- | --- | --- |"]
    for r in summ["events_by_type_split"]:
        L.append(f"| {r['controller_type']} | {r['split']} | {r['n']} |")
    pt = pd.DataFrame(summ["pairs_by_type_position_split"])
    if len(pt):
        tab = pt.pivot_table(index=["controller_type", "split"], columns="position", values="n",
                             fill_value=0, aggfunc="sum")
        L += ["", "## Pairs per controller type, split and position", "",
              "| Type | Split | " + " | ".join(f"pos {c}" for c in tab.columns) + " |",
              "| --- | --- |" + " --- |" * len(tab.columns)]
        for (ct, sp), r in tab.iterrows():
            L.append(f"| {ct} | {sp} | " + " | ".join(str(int(x)) for x in r) + " |")
    for thr, d in summ["labels"].items():
        L += ["", f"## Labels at threshold {thr} (pairs with D)", "",
              f"Overall: grows {d['overall'].get('grows', 0)}, dies {d['overall'].get('dies', 0)}, "
              f"dead band {d['overall'].get('dead_band', 0)}.", "",
              "| Type | Split | Grows | Dies | Dead band |", "| --- | --- | --- | --- | --- |"]
        t = pd.DataFrame(d["by_type_split"])
        if len(t):
            tab = t.pivot_table(index=["controller_type", "split"], columns="cls", values="n",
                                fill_value=0, aggfunc="sum")
            for (ct, sp), r in tab.iterrows():
                L.append(f"| {ct} | {sp} | {int(r.get('grows', 0))} | {int(r.get('dies', 0))} | "
                         f"{int(r.get('dead_band', 0))} |")
        t = pd.DataFrame(d["by_position"])
        if len(t):
            tab = t.pivot_table(index="position", columns="cls", values="n", fill_value=0,
                                aggfunc="sum")
            L += ["", "| Position | Grows | Dies | Dead band |", "| --- | --- | --- | --- |"]
            for pos, r in tab.iterrows():
                L.append(f"| {pos} | {int(r.get('grows', 0))} | {int(r.get('dies', 0))} | "
                         f"{int(r.get('dead_band', 0))} |")
    L += ["", "## Small-type rule (test set, primary label 1.05, scored pairs)", "",
          "| Type | Growing pairs | Dying pairs | Growing events | Dying events | Judged | Wide interval |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for ct, r in summ["small_type_rule_test"].items():
        L.append(f"| {ct} | {r['grow_pairs']} | {r['die_pairs']} | {r['grow_events']} | "
                 f"{r['die_events']} | {'yes' if r['judged'] else 'no'} | "
                 f"{'yes' if r['wide_interval'] else 'no'} |")
    mk = summ.get("makridis_comparison")
    if mk:
        ref = mk["reference"]
        L += ["", "## Comparison with Makridis et al. (2020)", "",
              f"Reference: {ref['events'][0]} events (Table 3) or {ref['events'][1]} (Table 2 sum); "
              f"growing pairs by position {'/'.join(map(str, ref['growing_by_position']))}, "
              f"{ref['growing_pairs']} of {ref['pairs']} pairs. Our analysed events: "
              f"{mk['analysed_events']}. Our event rule differs, so this is a sanity check.", "",
              "| Set | Events | Pairs | Growth measure | Pos 2 | Pos 3 | Pos 4 | Pos 5 | Growing pairs |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k in ("all_pairs_with_D", "all_pairs_with_D_acc_only", "events_with_all_four_pairs",
                  "events_with_all_four_pairs_acc_only"):
            r = mk[k]
            for crit, lab in (("D_gt_1", "D > 1.00"), ("eq6", "Eq. 6")):
                g = r[crit]["growing_by_position"]
                L.append(f"| {k.replace('_', ' ')} | {r['events']} | {r['pairs']} | {lab} | "
                         + " | ".join(str(g.get(p, g.get(str(p), 0))) for p in (2, 3, 4, 5))
                         + f" | {r[crit]['growing_pairs']} of {r['pairs']} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--config", default="Configs/events.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    ap.add_argument("--split", default="Configs/splits/by_run_time_blocks.toml")
    args = ap.parse_args(argv)
    ecfg, camps = load_config(args.config), load_config(args.campaigns)
    for name in args.campaign:
        split_cfg = load_config(args.split) if name == "astazero" else None
        cands, events, prs = run_campaign(name, camps, ecfg, split_cfg)
        out_dir = resolve(f"Data/processed/{name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        prs.to_parquet(out_dir / "events.parquet", index=False)
        events.to_parquet(out_dir / "event_list.parquet", index=False)
        cands.to_parquet(out_dir / "candidates.parquet", index=False)
        res = resolve(f"Results/events/{name}")
        res.mkdir(parents=True, exist_ok=True)
        summ = summarise(name, cands, events, prs, ecfg)
        if name == "astazero":
            summ["makridis_comparison"] = makridis_comparison(events, prs, ecfg)
        (res / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        (res / "summary.md").write_text(summary_markdown(summ, prs))
        print(json.dumps({k: summ[k] for k in ("slowdowns", "events_by_status", "analysed_events",
                                                "pairs")}, default=str))


if __name__ == "__main__":
    main()
