"""Candidate follower dip rules R0 to R3 (Checks/c9_dip_rule.py compares them on synthetic data).

Every rule measures one car's dip on its own recorded speed, with the A5 anchors of amendment 2:
start level = mean over [a0, kf); the search runs from kf (the leader's fall start); k_arr is the
leader's arrival t_arr' and k_cap = t_arr' + 60 s; the search never runs past k_cap, the last sample
of the 0.1 s grid that starts at kf (k_grid), or the last sample before the car's speed goes missing.

  R0  amendment 2 (v3): stop at the first k >= k_arr with v[k] >= min(v[k_arr..k]) + 0.5 m/s.
  R1  the same rise, but it must hold: stop at the first k >= k_arr with v[j] >= min(v[k_arr..k]) + 0.5
      for every j in [k, k + 5 s] (the hold must fit before the search end).
  R2  no stop test: the lowest speed over the whole capped search [kf, end].
  R3  stop at the car's own return to within 1 m/s of its start level: from the first k >= k_arr with
      v[k] < start - 1 m/s (exit), the first later sample with v >= start - 1 m/s; capped as R2. A car
      that is never below start - 1 m/s from k_arr on is searched to the end, as R2. (The exit test
      starts at k_arr for the reason of amendment 2, A5 reading 3: a merged dip-then-step event.)

The dip is the lowest speed over [kf, k_last]. "Still falling": no stop, and the end sample is strictly
below every earlier sample of [kf, end] (as v3). The returned dict has the keys of
phantomjam.events_v3.car_dip. No data is read here.
"""
from __future__ import annotations

import numpy as np

from phantomjam.events import DT, n_samples
from phantomjam.events_v3 import car_dip

RULES = ("R0", "R1", "R2", "R3")
DEFAULTS = {"rise_mps": 0.5, "hold_s": 5.0, "return_tol_mps": 1.0}


def search_end(v: np.ndarray, present: np.ndarray, kf: int, k_cap: int, k_grid: int) -> int:
    """Last sample of the search: the cap, the grid end, or the last sample before missing data."""
    k_hi = min(k_cap, k_grid, len(v) - 1)
    ok = present[kf:k_hi + 1] & np.isfinite(v[kf:k_hi + 1])
    miss = np.flatnonzero(~ok)
    return kf + int(miss[0]) - 1 if miss.size else k_hi


def _result(v, a0, kf, k_last, k_end, k_cap, stopped) -> dict:
    span = v[kf:k_last + 1]
    start = float(v[a0:kf].mean())
    low = float(span.min())
    still = bool(not stopped and span.size > 1 and span[-1] < span[:-1].min())
    return {"start": start, "low": low, "depth": start - low, "k_min": kf + int(np.argmin(span)),
            "k_last": k_last, "stopped": stopped, "still_falling": still,
            "end_reason": "rise" if stopped else ("cap" if k_end == k_cap else "data"),
            "span": span, "low_to_end": float(v[kf:k_end + 1].min())}


def car_dip_rule(v: np.ndarray, present: np.ndarray, a0: int, kf: int, k_arr: int, k_cap: int,
                 k_grid: int, rule: str, params: dict | None = None) -> dict:
    """One car's dip under rule R0, R1, R2 or R3 (absolute sample indices)."""
    p = {**DEFAULTS, **(params or {})}
    if rule == "R0":
        return car_dip(v, present, a0, kf, k_arr, k_cap, k_grid, p["rise_mps"])
    if rule not in RULES:
        raise ValueError(f"unknown dip rule {rule!r}")
    k_end = search_end(v, present, kf, k_cap, k_grid)
    if k_end < k_arr:
        raise ValueError("search ends before the leader's arrival (window not fully present)")
    if rule == "R2":
        return _result(v, a0, kf, k_end, k_end, k_cap, False)
    if rule == "R1":
        s2 = v[k_arr:k_end + 1]
        up = s2 >= np.minimum.accumulate(s2) + p["rise_mps"]
        n = n_samples(p["hold_s"], DT) + 1               # samples k .. k + hold, inclusive
        if up.size >= n:
            run = np.convolve(up.astype(np.int32), np.ones(n, np.int32), "valid") == n
            hit = np.flatnonzero(run)
        else:
            hit = np.array([], int)
        if hit.size:
            return _result(v, a0, kf, k_arr + int(hit[0]), k_end, k_cap, True)
        return _result(v, a0, kf, k_end, k_end, k_cap, False)
    # R3
    start = float(v[a0:kf].mean())
    band = start - p["return_tol_mps"]
    below = np.flatnonzero(v[k_arr:k_end + 1] < band)
    if below.size:
        k0 = k_arr + int(below[0])
        back = np.flatnonzero(v[k0:k_end + 1] >= band)
        if back.size:
            return _result(v, a0, kf, k0 + int(back[0]), k_end, k_cap, True)
    return _result(v, a0, kf, k_end, k_end, k_cap, False)


# ---------------------------------------------------------------- one event, any rule
def measure_event_rule(t: np.ndarray, leader_v: np.ndarray, cars: dict, a0: int, kf: int, a1: int,
                       cfg: dict, *, dip: dict, floor: float, lead_pos: int,
                       k_bound: int | None = None) -> tuple[dict, list[dict]]:
    """Drop-in for phantomjam.events.measure_event: amendment 2's A5 anchors, readings 2 to 6, with the
    follower search of `dip["rule"]` and the direct-leader floor `floor`.

    dip: {"rule", "arrive_tol_mps", "cap_s", "rise_mps", "hold_s", "return_tol_mps"}. With rule "R0"
    the dip columns equal phantomjam.events_v3.measure_event_v3's (Tests/test_events_v4.py).
    The platoon leader's depth is amendment 1's (window minimum), as under A5 reading 2.
    k_bound: last sample any follower search may use (amendment 3, A9 reading 3: the sample before
    the next leader slowdown's fall start); None = no such bound (c9, and v3 with rule "R0").
    """
    from phantomjam.events import label, measure_event
    from phantomjam.events_v3 import grid_end, window_dip, with_floor

    pr, lab = cfg["pair"], cfg["labels"]
    cfg_f = with_floor(cfg, floor)
    extra, rows = measure_event(t, leader_v, cars, a0, kf, a1, cfg_f)    # types, start levels, h
    lead_dip = leader_v[kf:a1]
    k_arr = kf + int(np.flatnonzero(lead_dip <= lead_dip.min() + dip["arrive_tol_mps"])[0])
    k_cap = k_arr + n_samples(dip["cap_s"])
    k_grid = grid_end(t, kf)
    k_lim = k_cap if k_bound is None else max(min(k_cap, k_bound), k_arr)
    t_arr3, t_cap = float(t[k_arr]), round(float(t[k_arr]) + dip["cap_s"], 1)
    extra = {**extra, "t_arr3": t_arr3, "t_cap": t_cap}
    rule = dip["rule"]
    dd = {p: car_dip_rule(cars[p]["v"], cars[p]["present"], a0, kf, k_arr, k_lim, k_grid, rule, dip)
          for p in sorted(cars)}
    if k_lim < k_cap:                           # relabel: the search ended at the next slowdown
        for d_ in dd.values():
            if d_["end_reason"] == "cap":
                d_["end_reason"] = "next_slowdown"
    n_last = n_samples(pr["min_in_last_s"])
    mk_ref = float(leader_v[a0:kf].max())
    out = []
    for r in rows:
        p = r["position"]
        f = dd[p]
        if p - 1 == lead_pos:
            ld = window_dip(cars[p]["v_lead"], a0, kf, a1)
        elif p - 1 in dd:
            ld = dd[p - 1]
        else:                                   # direct leader not a passing pair (A5 reading 4)
            ld = car_dip_rule(cars[p]["v_lead"], cars[p]["present"], a0, kf, k_arr, k_lim, k_grid,
                              rule, dip)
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
            # W1 check: how far below its dip each car goes before the end of its capped search
            "foll_lower_before_cap": f["low"] - f["low_to_end"],
            "lead_lower_before_cap": ld["low"] - ld["low_to_end"],
        })
        q["lower_before_cap"] = bool(max(q["foll_lower_before_cap"], q["lead_lower_before_cap"])
                                     > dip["rise_mps"])
        out.append(q)
    return extra, out
