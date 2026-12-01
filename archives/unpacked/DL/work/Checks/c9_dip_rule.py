"""c9: which follower dip rule measures D best? (amendment 3, A9; 24 Nov 2026; synthetic, label-free)

Deviation W1 (Results/events_v3/deviations.md): the v3 rule stops a follower's search at the first
0.5 m/s rise, which is sometimes a wobble before the car's lowest point. c9 compares candidate rules
on simulated platoons whose true D is known, applying each rule exactly as the event code does: the
simulated speeds go through phantomjam.events_v2.extract_run_v2 (event detection on the leader, the
A1 windows, merging) with phantomjam.dip_rules.measure_event_rule (A5 anchors t_arr' and cap
t_arr' + 60 s, the 0.75 m/s direct-leader floor, the truncation rules).

Rules (phantomjam.dip_rules):
  R0  v3: stop at the first 0.5 m/s rise above the running minimum (reference only, not a candidate)
  R1  a 0.5 m/s rise that must hold for 5 s
  R2  the follower's lowest speed over the whole capped search (leader arrival + 60 s)
  R3  the lowest speed up to the follower's own return to within 1 m/s of its start level, capped as R2

Simulation (dt = 0.1 s, semi-implicit Euler). 5 cars. Car 1 follows a prescribed profile; cars 2 to 5
follow IDM (delta = 4, car length 5 m) with a response delay: the IDM command, computed from inputs
seen 0.3 s late (perception dead time), reaches the car through a first-order lag of time constant tau
(a' = (a_IDM - a) / tau). Parameters drawn per car:
  ACC-like:   tau U(0.5, 3) s, T U(1.0, 2.5) s, a U(1.0, 2.0), b U(1.5, 3.0), AR(1) accel SD U(0.02, 0.06)
  human-like: tau U(1, 4) s,   T U(1.5, 2.5) s, a U(0.6, 1.5), b U(1.0, 2.5), AR(1) accel SD U(0.05, 0.15)
  both: s0 U(2, 4) m, v0 U(30, 40) m/s, AR(1) rho 0.95 per step (m/s^2, added to the acceleration).
  Pre-event oscillation in 30% of runs: each follower gets a sinusoidal acceleration forcing, speed
  amplitude U(0.3, 1.0) m/s, period U(10, 40) s, random phase, present over the whole run.
  Speed measurement noise (white, every car), one class per run: 0.02 m/s, 0.05 m/s, or U(0.1, 0.3)
  m/s (low-grade GPS).
  Leader: start speed U(12, 28) m/s, fall U(2, 8) m/s (at most start - 4) over U(3, 10) s (cosine) at
  t0 = 60 + U(0, 5) s. Half the runs recover (hold U(0, 10) s, rise back over U(5, 40) s); half hold
  the low speed U(60, 300) s, as the openACC 4 Jul perturbations, then rise back over U(10, 30) s.
  Every run lasts 500 s and starts at the equilibrium gap of each follower.
  A run is redrawn if any gap falls below 0.5 m (a collision) in either simulation; redraws are counted.
Revision before the full run (24 Nov 2026): a 15-run smoke test used a pure dead time tau on every
IDM input and AR(1) SDs up to 0.3 m/s^2. 53 of 68 human-like draws collided and true D reached 5 per
pair, far outside any observed platoon, so the follower law was changed to the lag form above (noise-
free scan: collision-free over the stated ranges, true D 0.96 to 1.7, low point 1.5 to 5 s later per
car) and the AR(1) SDs were lowered. The smoke test also printed its rule table (R2 had the lowest
score there); the revision was made on the collision and realism grounds only, and the choice rule
below was not changed.
True D: from the same run with every noise source off (no AR(1) noise, no oscillation forcing, no
measurement noise): each car's depth = its start speed minus its lowest speed over the whole run
after t0 (its full response), D = follower depth / direct-leader depth.
Scored: pairs where the event code gives a D (event found and analysed, no truncation, direct leader
above the floor). Error = |D_est - D_true|. Label disagreement: the 1.05 / 0.95 label (grows, dies,
dead band) of D_est differs from that of D_true. Reported separately for ACC-like and human-like runs.

Choice rule, fixed before the first run: among R1, R2 and R3, the rule with the lowest score, where
score = the larger of its ACC-like and human-like 95th-percentile errors ("across both": a rule must be
good for both kinds of follower). Rules within 0.01 of the lowest score are tied; a tie goes to the
simplest, in the order R2 (no stop test), R3 (one band test), R1 (rise plus hold).

Synthetic only. Touches no openACC or other real data, event, D or label.
Run from inside Checks/:  python c9_dip_rule.py [--n 800] [--out ../Results/events_v4/c9_dip_rule.md]
"""
from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from phantomjam.dip_rules import measure_event_rule
from phantomjam.events import label
from phantomjam.events_v2 import extract_run_v2
from phantomjam.events_v3 import load_v3_config

DT = 0.1
T_END = 500.0
N_CARS = 5
CAR_LEN = 5.0
DEAD_S = 0.3                             # perception dead time
RULES = ("R0", "R1", "R2", "R3")
CANDIDATES = ("R2", "R3", "R1")          # simplest first (tie order)
TIE = 0.01
NOISE_CLASSES = ("2 cm/s", "5 cm/s", "GPS 0.1-0.3 m/s")
TYPES = {
    "ACC-like": {"tau": (0.5, 3.0), "T": (1.0, 2.5), "a": (1.0, 2.0), "b": (1.5, 3.0),
                 "ar_sd": (0.02, 0.06)},
    "human-like": {"tau": (1.0, 4.0), "T": (1.5, 2.5), "a": (0.6, 1.5), "b": (1.0, 2.5),
                   "ar_sd": (0.05, 0.15)},
}
DIP = {"arrive_tol_mps": 0.5, "cap_s": 60.0, "rise_mps": 0.5, "hold_s": 5.0, "return_tol_mps": 1.0}
FLOOR = 0.75


def cosine(t, t0, dur):
    return 0.5 * (1 - np.cos(np.pi * np.clip((t - t0) / dur, 0, 1)))


def draw(rng, kind: str) -> dict:
    p = TYPES[kind]
    u = lambda lo_hi, n=N_CARS - 1: rng.uniform(*lo_hi, n)  # noqa: E731
    V = rng.uniform(12, 28)
    H = min(rng.uniform(2, 8), V - 4)
    held = bool(rng.random() < 0.5)
    sc = {"kind": kind, "V": V, "H": H, "held": held, "t0": 60 + rng.uniform(0, 5),
          "t_fall_dur": rng.uniform(3, 10),
          "hold": rng.uniform(60, 300) if held else rng.uniform(0, 10),
          "rise": rng.uniform(10, 30) if held else rng.uniform(5, 40),
          "tau": u(p["tau"]), "T": u(p["T"]), "a": u(p["a"]), "b": u(p["b"]), "s0": u((2, 4)),
          "v0": u((30, 40)), "ar_sd": u(p["ar_sd"]), "rho": 0.95,
          "osc": bool(rng.random() < 0.3), "osc_amp": u((0.3, 1.0)), "osc_per": u((10, 40)),
          "osc_ph": u((0, 2 * np.pi)), "noise_class": int(rng.integers(3))}
    sc["meas_sd"] = (0.02, 0.05, rng.uniform(0.1, 0.3))[sc["noise_class"]]
    return sc


def leader_profile(sc, t):
    t1 = sc["t0"] + sc["t_fall_dur"] + sc["hold"]
    return sc["V"] - sc["H"] * (cosine(t, sc["t0"], sc["t_fall_dur"]) - cosine(t, t1, sc["rise"]))


def simulate(sc, t, noisy: bool, rng):
    """Speeds (N_CARS, K) and the smallest gap. Car 1 follows the profile exactly."""
    K = len(t)
    nf = N_CARS - 1
    V, T, a, b, s0, v0 = sc["V"], sc["T"], sc["a"], sc["b"], sc["s0"], sc["v0"]
    d = int(round(DEAD_S / DT))
    tau = sc["tau"]
    se = (s0 + V * T) / np.sqrt(1 - (V / v0) ** 4)
    v = np.zeros((K, N_CARS))
    x = np.zeros((K, N_CARS))
    v[:, 0] = leader_profile(sc, t)
    x[:, 0] = np.concatenate([[0.0], np.cumsum(v[1:, 0]) * DT])
    v[0, 1:] = V
    x[0, 1:] = -np.cumsum(se + CAR_LEN)
    acc = np.zeros(nf)
    xi = np.zeros(nf)
    rho, sd = sc["rho"], sc["ar_sd"]
    w = 2 * np.pi / sc["osc_per"]
    amp_a = sc["osc_amp"] * w if (noisy and sc["osc"]) else np.zeros(nf)
    eps = rng.normal(size=(K, nf)) if noisy else None
    min_gap = np.inf
    for k in range(K - 1):
        kk = max(k - d, 0)
        vd, vld = v[kk, 1:], v[kk, :-1]
        gap = np.maximum(x[kk, :-1] - x[kk, 1:] - CAR_LEN, 0.1)
        s_star = s0 + np.maximum(0.0, vd * T + vd * (vd - vld) / (2 * np.sqrt(a * b)))
        a_cmd = a * (1 - (vd / v0) ** 4 - (s_star / gap) ** 2)
        acc = acc + DT * (a_cmd - acc) / tau
        a_k = acc
        if noisy:
            xi = rho * xi + sd * np.sqrt(1 - rho ** 2) * eps[k]
            a_k = acc + xi + amp_a * np.cos(w * t[k] + sc["osc_ph"])
        v[k + 1, 1:] = np.maximum(v[k, 1:] + DT * a_k, 0.0)
        x[k + 1, 1:] = x[k, 1:] + DT * v[k + 1, 1:]
        min_gap = min(min_gap, float((x[k + 1, :-1] - x[k + 1, 1:] - CAR_LEN).min()))
    return v.T, min_gap


def true_D(sc, t, v_true) -> dict:
    pre = (t >= sc["t0"] - 5) & (t < sc["t0"])
    post = t >= sc["t0"]
    depth = v_true[:, pre].mean(axis=1) - v_true[:, post].min(axis=1)
    return {p: float(depth[p - 1] / depth[p - 2]) if depth[p - 2] > 0 else np.nan
            for p in range(2, N_CARS + 1)}


def measured(sc, t, v_meas, gap_ref, cfg, cfg2, rule) -> dict:
    cars = {p: {"v": v_meas[p - 1], "v_lead": v_meas[p - 2], "gap": gap_ref[p - 2],
                "present": np.ones(len(t), bool), "type": np.full(len(t), "ACC-min", dtype=object),
                "follower_vehicle": "sim", "leader_vehicle": "sim"} for p in range(2, N_CARS + 1)}
    m = partial(measure_event_rule, dip={**DIP, "rule": rule}, floor=FLOOR, lead_pos=1)
    _, ev, prs = extract_run_v2(t, v_meas[0], cars, cfg, cfg2, measure=m)
    hit = [i for i, e in enumerate(ev) if e["status"] == "analysed"
           and sc["t0"] - 10 <= e["t_fall"] <= sc["t0"] + 15]
    if not hit:
        return {"found": False}
    rows = [r for r in prs if r["_event"] == hit[0]]
    return {"found": True, **{r["position"]: (r["D"], r["no_label_reason"]) for r in rows}}


def cls(D, thr=1.05):
    lab = label(D, thr)
    return "dead_band" if np.isnan(lab) else ("grows" if lab == 1 else "dies")


def run(n_per_type: int, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    cfg, cfg2, _ = load_v3_config()
    rng = np.random.default_rng(seed)
    t = np.round(np.arange(0, T_END, DT), 1)
    rows, redraws = [], {k: 0 for k in TYPES}
    for kind in TYPES:
        done = 0
        while done < n_per_type:
            sc = draw(rng, kind)
            v_true, g1 = simulate(sc, t, False, rng)
            v_sim, g2 = simulate(sc, t, True, rng)
            if min(g1, g2) < 0.5:
                redraws[kind] += 1
                continue
            v_meas = v_sim + rng.normal(0, sc["meas_sd"], v_sim.shape)
            # gap only feeds h_prefall (not D); the noise-free gap is enough
            gap_ref = np.full((N_CARS - 1, len(t)), 30.0)
            Dt = true_D(sc, t, v_true)
            for rule in RULES:
                m = measured(sc, t, v_meas, gap_ref, cfg, cfg2, rule)
                for p in range(2, N_CARS + 1):
                    D_est, reason = m.get(p, (np.nan, "event_not_found"))
                    rows.append({"run": f"{kind}_{done}", "kind": kind, "rule": rule, "position": p,
                                 "held": sc["held"], "osc": sc["osc"],
                                 "noise": NOISE_CLASSES[sc["noise_class"]], "D_true": Dt[p],
                                 "D_est": D_est, "no_D": reason})
            done += 1
    return pd.DataFrame(rows), redraws


def score(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (rule, kind), g in df.groupby(["rule", "kind"]):
        ok = g[g["D_est"].notna() & g["D_true"].notna()]
        err = (ok["D_est"] - ok["D_true"]).abs()
        dis = np.mean([cls(a) != cls(b) for a, b in zip(ok["D_est"], ok["D_true"])])
        out.append({"rule": rule, "kind": kind, "pairs": len(g), "with_D": len(ok),
                    "no_D_share": 1 - len(ok) / len(g),
                    "median_err": float(err.median()), "p95_err": float(err.quantile(0.95)),
                    "median_signed": float((ok["D_est"] - ok["D_true"]).median()),
                    "label_disagree": float(dis)})
    return pd.DataFrame(out)


def choose(tab: pd.DataFrame) -> tuple[str, dict]:
    s = {r: float(tab[tab["rule"] == r]["p95_err"].max()) for r in CANDIDATES}
    best = min(s.values())
    tied = [r for r in CANDIDATES if s[r] <= best + TIE]
    return tied[0], s


def markdown(df, redraws, n) -> str:
    tab = score(df)
    rule, s = choose(tab)
    L = ["# Dip rule check (c9, amendment 3, A9)", "",
         "Produced by `Checks/c9_dip_rule.py` (synthetic only: no openACC or other real data, event, D "
         "or label). Each candidate rule is applied through the event code "
         "(`phantomjam.events_v2.extract_run_v2` with `phantomjam.dip_rules.measure_event_rule`: A1 "
         "windows, A5 anchors, cap t_arr' + 60 s, floor 0.75 m/s). True D from the same run with every "
         "noise source off, using each car's full response. Setup and choice rule: the script's "
         "docstring.", "",
         f"{n} runs per follower kind (seed 0), 4 pairs each; runs redrawn after a collision: "
         + ", ".join(f"{k} {v}" for k, v in redraws.items()) + ".", "",
         "## Error of D per rule and follower kind", "",
         "|D_est − D_true| over pairs where the event code gives a D. Label disagreement: the 1.05 / "
         "0.95 label (grows, dies, dead band) of D_est differs from that of D_true. No D: event not "
         "found or analysed, truncation, or direct leader below the floor.", "",
         "| Rule | Follower kind | Pairs | With D | No D | Median error | 95th pct error | "
         "Median signed error | Label disagreement |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in tab.iterrows():
        L.append(f"| {r['rule']}{' (reference)' if r['rule'] == 'R0' else ''} | {r['kind']} | "
                 f"{r['pairs']} | {r['with_D']} | {r['no_D_share']:.1%} | {r['median_err']:.3f} | "
                 f"{r['p95_err']:.3f} | {r['median_signed']:+.3f} | {r['label_disagree']:.1%} |")
    L += ["", "## Choice", "",
          "Score = the larger of the ACC-like and human-like 95th-percentile errors; lowest wins; "
          f"within {TIE} of the lowest is a tie, which goes to the simplest (R2, then R3, then R1).", "",
          "| Rule | Score |", "| --- | --- |"]
    L += [f"| {r} | {v:.3f} |" for r, v in s.items()]
    L += ["", f"**Chosen rule: {rule}.**", "",
          "## Breakdown (95th-percentile error / label disagreement)", ""]
    for col, vals in (("noise", NOISE_CLASSES), ("held", (False, True)), ("osc", (False, True)),
                      ("position", (2, 3, 4, 5))):
        name = {"noise": "Measurement noise", "held": "Leader holds the low speed",
                "osc": "Followers oscillate before the event", "position": "Follower position"}[col]
        L += [f"### {name}", "", "| Rule | Kind | " + " | ".join(str(v) for v in vals) + " |",
              "| --- | --- |" + " --- |" * len(vals)]
        for (rule_, kind), g in df.groupby(["rule", "kind"]):
            cells = []
            for v in vals:
                ok = g[(g[col] == v) & g["D_est"].notna() & g["D_true"].notna()]
                if not len(ok):
                    cells.append("-")
                    continue
                err = (ok["D_est"] - ok["D_true"]).abs()
                dis = np.mean([cls(a) != cls(b) for a, b in zip(ok["D_est"], ok["D_true"])])
                cells.append(f"{err.quantile(0.95):.3f} / {dis:.0%}")
            L.append(f"| {rule_} | {kind} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### Reasons for no D", "", "| Rule | Kind | Reason | Pairs |", "| --- | --- | --- | --- |"]
    for (rule_, kind, reason), g in df[df["D_est"].isna()].groupby(["rule", "kind", "no_D"]):
        L.append(f"| {rule_} | {kind} | {reason} | {len(g)} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=800, help="runs per follower kind")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    df, redraws = run(args.n)
    md = markdown(df, redraws, args.n)
    print(md)
    print(f"run time {time.time() - t0:.0f} s")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
