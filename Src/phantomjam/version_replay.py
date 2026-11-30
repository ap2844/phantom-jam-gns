"""Pair-mode replay under each label version's own window and depth rules (v1 to v4).

The label code is reused unchanged; no event module is edited. For one event x pair:

1. The follower is simulated on the raw file's 0.1 s grid from the recorded speed and gap at
   window_start, against its recorded direct leader (speed and position from the pair table, never
   simulated). The update is that of phantomjam.idm_replay.simulate_pair: dv = v_lead - v,
   v' = max(0, v + a dt), gap' = gap + (x_lead[i+1] - x_lead[i]) - v' dt (semi-implicit Euler).
   The simulation runs from window_start for as long as the car's pair-table rows are present and the
   time grid is unbroken, up to the last sample the version's rule may read (window end for v1 and v2;
   the later of window end and t_arr' + 60 s for v3 and v4).
2. The simulated speed replaces the recorded speed of that car, and the version's own measure function
   runs on it exactly as the label run calls it:
      v1  phantomjam.events.measure_event (registered; window [t_fall, t_rec + 20 s])
      v2  phantomjam.events.measure_event on the v2 window (amendment 1)
      v3  phantomjam.events_v3.measure_event_v3 (amendment 2, A5 search, A6 floor)
      v4  phantomjam.events_v4.measure_event_v4 (amendment 3, rule R2, next-slowdown boundary)
   so the start level (mean over [window_start, t_fall)) and the dip are both read from the simulated
   speed.
3. D_hat = simulated follower depth / the recorded lead_depth of that version's event table (the same
   denominator as the label). A simulated speed still falling at the end of its search keeps its lowest
   speed (D_hat is never truncated); such cases are counted (column sim_still_falling).

Fed with the recorded speed instead of a simulation (`recorded_depth`), step 2 reproduces the label D
of every pair (Tests/test_version_replay.py).

Note: the committed v4 replays (idm_replay, mlp_replay) take the start level from the RECORDED
foll_start. This module reads it from the simulated speed, as the rule text says ("the simulated
follower speed goes through the window and depth rules"). The Colab job reports both for v4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config, resolve
from .events import DT, build_cars, leader_series, measure_event, n_samples
from .events_v3 import measure_event_v3
from .events_v4 import load_v4_config, measure_event_v4
from .idm import idm_acceleration

VERSIONS = ("v1", "v2", "v3", "v4")
EVENT_FILES = {"v1": "events.parquet", "v2": "events_v2.parquet", "v3": "events_v3.parquet",
               "v4": "events_v4.parquet"}
VERSION_LABELS = {"v1": "registered analysis", "v2": "amended analysis",
                  "v3": "amended analysis (2)", "v4": "amended analysis (3)"}


def rule_configs() -> dict:
    """The registered config (floor 1 m/s) and the v3 and v4 configs, as the label runs load them."""
    cfg, _cfg2, cfg3, cfg4 = load_v4_config()
    return {"cfg": cfg, "cfg3": cfg3, "cfg4": cfg4}


def measure_version(version: str, t, leader_v, cars, a0: int, kf: int, a1: int, lead_pos: int,
                    rc: dict) -> list[dict]:
    """Pair rows of one event under `version`'s own measure function (one row per car in `cars`)."""
    if version in ("v1", "v2"):
        return measure_event(t, leader_v, cars, a0, kf, a1, rc["cfg"])[1]
    if version == "v3":
        return measure_event_v3(t, leader_v, cars, a0, kf, a1, rc["cfg"], cfg3=rc["cfg3"],
                                lead_pos=lead_pos)[1]
    if version == "v4":
        return measure_event_v4(t, leader_v, cars, a0, kf, a1, rc["cfg"], cfg3=rc["cfg3"],
                                cfg4=rc["cfg4"], lead_pos=lead_pos,
                                floor=rc["cfg4"]["floor"]["min_leader_depth_mps"], compare_v3=False)[1]
    raise ValueError(f"unknown version {version!r}")


def needed_end(version: str, t, leader_v, kf: int, a1: int, rc: dict) -> int:
    """Last sample the version's rule may read for a follower."""
    k = a1 - 1
    if version in ("v3", "v4"):
        d = rc["cfg3"]["dip_v3"] if version == "v3" else rc["cfg4"]["dip_v4"]
        lead_dip = leader_v[kf:a1]
        k_arr = kf + int(np.flatnonzero(lead_dip <= lead_dip.min() + d["arrive_tol_mps"])[0])
        k = max(k, k_arr + n_samples(d["cap_s"]))
    return min(k, len(t) - 1)


def simulate_on_grid(t, car: dict, x_lead, a0: int, k_need: int, accel_fn) -> dict:
    """Simulate one follower from sample a0 on the file grid (see the module docstring, step 1).

    car: build_cars() entry (v, v_lead, gap, present). x_lead: direct-leader position on the grid.
    accel_fn(gap, speed, dv) -> acceleration (dv = v_lead - v). Returns the follower speed array with the
    simulated values on [a0, k_end] and NaN on (k_end, k_need], the simulated gap, k_end and the count
    of non-positive simulated gaps.
    """
    v_rec, gap_rec, v_lead, present = car["v"], car["gap"], car["v_lead"], car["present"]
    seg = slice(a0, k_need + 1)
    ok = present[seg] & np.isfinite(v_lead[seg]) & np.isfinite(x_lead[seg])
    steps_ok = np.abs(np.diff(t[seg]) - DT) < 1e-6
    bad = np.flatnonzero(~ok)
    k_end = a0 + int(bad[0]) - 1 if bad.size else k_need
    brk = np.flatnonzero(~steps_ok[: max(k_end - a0, 0)])
    if brk.size:
        k_end = a0 + int(brk[0])
    if k_end < a0 or not (np.isfinite(v_rec[a0]) and np.isfinite(gap_rec[a0])):
        raise ValueError("no recorded state at window_start")
    v = np.array(v_rec, dtype=float, copy=True)
    gap = np.full(len(t), np.nan)
    v[a0] = max(float(v_rec[a0]), 0.0)
    gap[a0] = float(gap_rec[a0])
    nonpositive = int(gap[a0] <= 0.0)
    for i in range(a0, k_end):
        speed, g = v[i], gap[i]
        dv = v_lead[i] - speed
        acc = float(accel_fn(g, speed, dv))
        ns = max(0.0, speed + acc * DT)
        ng = g + (x_lead[i + 1] - x_lead[i]) - ns * DT
        v[i + 1], gap[i + 1] = ns, ng
        if ng <= 0.0:
            nonpositive += 1
    v[k_end + 1: k_need + 1] = np.nan
    return {"v": v, "gap": gap, "k_end": k_end, "nonpositive_gaps": nonpositive}


def version_depth(version: str, t, leader_v, cars: dict, lead_pos: int, x_lead: dict, p: int,
                  anchors: tuple[int, int, int], rc: dict, accel_fn=None) -> dict:
    """Follower depth of car p under `version`'s rules, on its recorded speed (accel_fn None) or on a
    simulation with accel_fn. anchors = (a0, kf, a1) as in the label run."""
    a0, kf, a1 = anchors
    sim = None
    # Only car p is passed: every measure function computes a follower's start, dip and depth from that
    # car's own arrays (the other cars only enter the direct-leader columns, which are not used here,
    # since D_hat divides by the recorded lead_depth). Tests check this against the label run.
    use = {p: cars[p]}
    if accel_fn is not None:
        k_need = needed_end(version, t, leader_v, kf, a1, rc)
        sim = simulate_on_grid(t, cars[p], x_lead[p], a0, k_need, accel_fn)
        use = {p: {**cars[p], "v": sim["v"]}}
    rows = measure_version(version, t, leader_v, use, a0, kf, a1, lead_pos, rc)
    r = rows[0]
    return {"start": float(r["foll_start"]), "low": float(r["foll_min"]),
            "depth": float(r["foll_depth"]),
            "still_falling": bool(r.get("foll_still_falling", False)),
            "search_end": float(r["foll_search_end"]) if "foll_search_end" in r else float(t[a1 - 1]),
            "nonpositive_gaps": sim["nonpositive_gaps"] if sim else 0,
            "sim_end": float(t[sim["k_end"]]) if sim else np.nan}


# ---------------------------------------------------------------- real data
class FileGrid:
    """One raw file's time grid, platoon-leader speed and per-follower arrays (as the label run builds
    them), plus each follower's direct-leader position from the pair table."""

    def __init__(self, campaign_cfg: dict, file_name: str, pf: pd.DataFrame):
        self.t, self.leader_v, self.lead_pos = leader_series(campaign_cfg, file_name)
        self.cars = build_cars(pf, self.t, self.lead_pos)
        self.index = {round(float(x), 1): i for i, x in enumerate(np.round(self.t, 1))}
        self.x_lead = {}
        for p, g in pf.groupby("position", observed=True):
            arr = np.full(len(self.t), np.nan)
            ii = np.array([self.index[round(float(x), 1)] for x in g["t"].to_numpy()])
            arr[ii] = g["x_lead"].to_numpy(dtype=float)
            self.x_lead[int(p)] = arr

    def anchors(self, ev) -> tuple[int, int, int]:
        i = self.index
        return (i[round(float(ev["window_start"]), 1)], i[round(float(ev["t_fall"]), 1)],
                i[round(float(ev["window_end"]), 1)] + 1)


class Replayer:
    """D_hat for event rows of any version, on one campaign's raw files and pair table."""

    def __init__(self, pairs: pd.DataFrame, campaign: str = "astazero",
                 campaigns_file: str = "Configs/campaigns.toml"):
        self.campaign_cfg = load_config(campaigns_file)["campaign"][campaign]
        self.by_file = {str(f): g for f, g in pairs.groupby("file", observed=True, sort=False)}
        self.rc = rule_configs()
        self._grids: dict[str, FileGrid] = {}

    def grid(self, file_name: str) -> FileGrid:
        if file_name not in self._grids:
            self._grids[file_name] = FileGrid(self.campaign_cfg, file_name, self.by_file[file_name])
        return self._grids[file_name]

    def depth(self, version: str, ev, accel_fn=None) -> dict:
        g = self.grid(str(ev["file"]))
        return version_depth(version, g.t, g.leader_v, g.cars, g.lead_pos, g.x_lead,
                             int(ev["position"]), g.anchors(ev), self.rc, accel_fn)

    def dhat(self, version: str, ev, accel_fn=None) -> dict:
        d = self.depth(version, ev, accel_fn)
        lead = float(ev["lead_depth"])
        d["D_hat"] = d["depth"] / lead if np.isfinite(lead) and lead > 0 else np.nan
        return d


def load_version_events(version: str, campaign: str = "astazero") -> pd.DataFrame:
    return pd.read_parquet(resolve(f"Data/processed/{campaign}/{EVENT_FILES[version]}"))


def replay_table(replayer: Replayer, version: str, events: pd.DataFrame, accel_for_row) -> pd.DataFrame:
    """One row per event row. accel_for_row(row_number, controller_type) -> accel_fn (row_number is
    the 0-based position in `events`, the stream index the B4 replay uses for its noise seeds)."""
    out = []
    for k, (_, ev) in enumerate(events.iterrows()):
        r = {"event_id": ev["event_id"], "pair_id": int(ev["position"]),
             "controller_type": str(ev["controller_type"]), "D_hat": np.nan, "sim_start": np.nan,
             "sim_min": np.nan, "sim_still_falling": np.nan, "nonpositive_gaps": np.nan,
             "replay_status": "ok"}
        try:
            d = replayer.dhat(version, ev, accel_for_row(k, str(ev["controller_type"])))
            r.update(D_hat=d["D_hat"], sim_start=d["start"], sim_min=d["low"],
                     sim_still_falling=d["still_falling"], nonpositive_gaps=d["nonpositive_gaps"])
        except Exception as exc:  # recorded, not hidden
            r["replay_status"] = f"error: {type(exc).__name__}: {exc}"
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- acceleration laws
def idm_accel(params):
    return lambda gap, speed, dv: idm_acceleration(gap, speed, dv, params)


def idm_ar1_accel(params, rho: float, sigma: float, rng: np.random.Generator):
    """Baseline 4's noise rule (idm_ar1_replay.simulate_pair): xi drawn from its stationary law at the
    start, added to the IDM acceleration, then xi <- rho xi + N(0, sigma) after every step."""
    state = [float(rng.normal(0.0, sigma / np.sqrt(1.0 - rho ** 2)))]

    def f(gap, speed, dv):
        a = idm_acceleration(gap, speed, dv, params) + state[0]
        state[0] = rho * state[0] + float(rng.normal(0.0, sigma))
        return a
    return f


def b4_rng(seed: int, row_number: int) -> np.random.Generator:
    """The stream idm_ar1_replay uses for one (noise seed, event row)."""
    return np.random.default_rng(np.random.SeedSequence([seed, row_number]))
