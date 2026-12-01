"""c10a: c9's R2 with and without the next-slowdown boundary (amendment 3, A9 reading 3). Report only.

The same simulated platoons as c9 (seed 0, 800 runs per kind, same draws), scored with rule R2 only:
  R2       the capped search to leader arrival + 60 s (c9's own R2),
  R2+B     the search also ends before the next leader slowdown's fall start, found on the measured
           leader speed with phantomjam.events_v4.next_fall_index, as the v4 event code does.
Touches no registered file, event, D or label.  Run from inside Checks/:  python c10_r2_boundary.py
"""
import sys
from functools import partial

import numpy as np

import c9_dip_rule as c9
from phantomjam.dip_rules import measure_event_rule
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v4 import next_fall_index

N_BOUNDED = {"n": 0, "n_events": 0}


def measured(sc, t, v_meas, gap_ref, cfg, cfg2, rule):
    cars = {p: {"v": v_meas[p - 1], "v_lead": v_meas[p - 2], "gap": gap_ref[p - 2],
                "present": np.ones(len(t), bool), "type": np.full(len(t), "ACC-min", dtype=object),
                "follower_vehicle": "sim", "leader_vehicle": "sim"} for p in range(2, c9.N_CARS + 1)}
    dip = {**c9.DIP, "rule": "R2"}

    def m(t_, lv, cars_, a0, kf, a1, cfg_):
        kb = None
        if rule == "R2B":
            kn = next_fall_index(t_, lv, a1, cfg_["event"])
            N_BOUNDED["n_events"] += 1
            if kn is not None:
                N_BOUNDED["n"] += 1
                kb = kn - 1
        return measure_event_rule(t_, lv, cars_, a0, kf, a1, cfg_, dip=dip, floor=c9.FLOOR,
                                  lead_pos=1, k_bound=kb)

    _, ev, prs = extract_run_v2(t, v_meas[0], cars, cfg, cfg2, measure=m)
    hit = [i for i, e in enumerate(ev) if e["status"] == "analysed"
           and sc["t0"] - 10 <= e["t_fall"] <= sc["t0"] + 15]
    if not hit:
        return {"found": False}
    rows = [r for r in prs if r["_event"] == hit[0]]
    return {"found": True, **{r["position"]: (r["D"], r["no_label_reason"]) for r in rows}}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    c9.measured = measured
    c9.RULES = ("R2", "R2B")
    df, redraws = c9.run(n)
    tab = c9.score(df)
    print(tab.to_string())
    print("score (max p95):", tab.groupby("rule")["p95_err"].max().to_dict())
    print("boundary found in", N_BOUNDED, "event extractions")
    a = df[df.rule == "R2"].reset_index(drop=True)
    b = df[df.rule == "R2B"].reset_index(drop=True)
    same = (a["D_est"].fillna(-1) == b["D_est"].fillna(-1)).mean()
    print("share of pairs with identical D_est:", same)
    tab.to_csv(sys.argv[2] if len(sys.argv) > 2 else "/dev/null", index=False)
