"""S6: IDM / IDM-AR(1) checks.

Ports (statement for statement) the IDM law of src_main idm.py and the event replays of
idm_replay.py / idm_ar1_replay.py, and runs Subhi's fitted parameters through the canonical numpy
replay (replay_np) to attribute every difference between his stored D_hat and a canonical replay.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from phantomjam.evaluate import spearman
from phantomjam.stage0 import subhi_data as sd
from phantomjam.stage0.common import SUB_MODELS, TYPES
from phantomjam.stage0.replay_np import replay_events

DT = 0.1
IDM_KEYS = ("v0_mps", "T_s", "s0_m", "a_mps2", "b_mps2")
EPS = 1e-6


def load_params() -> tuple[dict, dict]:
    idm = json.loads((SUB_MODELS / "baseline3_idm" / "idm_parameters.json").read_text())
    ar1 = json.loads((SUB_MODELS / "baseline4_idm_ar1" / "ar1_parameters.json").read_text())
    return idm, ar1


# ------------------------------------------------------------------ IDM law (src_main idm.py)
def idm_acc_scalar(gap, speed, dv, p: dict) -> float:
    gap = max(float(gap), EPS)
    speed = max(float(speed), 0.0)
    desired = p["s0_m"] + max(0.0, speed * p["T_s"] - speed * dv / (2.0 * math.sqrt(p["a_mps2"] * p["b_mps2"])))
    return p["a_mps2"] * (1.0 - (speed / p["v0_mps"]) ** p["delta"] - (desired / gap) ** 2)


class IDMSystem:
    """Vectorised idm_acceleration for x=[gap, dv, v] physical, c = index into TYPES. dtype float32 or 64."""

    def __init__(self, idm_results: dict, dtype=np.float32):
        self.dtype = dtype
        self.p = np.array([[idm_results[t]["parameters"][k] for k in IDM_KEYS] for t in TYPES], dtype=dtype)
        self.delta = np.array([idm_results[t]["parameters"].get("delta", 4.0) for t in TYPES], dtype=dtype)

    def __call__(self, x, c):
        x = np.asarray(x, dtype=self.dtype)
        p, delta = self.p[c], self.delta[c]
        v0, T, s0, a, b = (p[:, i] for i in range(5))
        gap = np.maximum(x[:, 0], self.dtype(EPS))
        dv = x[:, 1]
        speed = np.maximum(x[:, 2], self.dtype(0))
        desired = s0 + np.maximum(self.dtype(0), speed * T - speed * dv / (self.dtype(2) * np.sqrt(a * b)))
        acc = a * (self.dtype(1) - (speed / v0) ** delta - (desired / gap) ** self.dtype(2))
        return acc.astype(self.dtype)


# ------------------------------------------------------------------ Subhi's event replay (ports)
def _time_index(times, target):
    if not np.isfinite(target):
        raise ValueError(f"Invalid requested time: {target}")
    idx = int(np.argmin(np.abs(times - float(target))))
    if not np.isclose(times[idx], float(target), atol=1e-5):
        raise ValueError(f"Time {target} is not on the pair-table time grid.")
    return idx


def subhi_simulate_pair(pair: pd.DataFrame, window_start, t_fall, search_end, p: dict, start_level="recorded",
                        foll_start=None, rho=None, sigma=None, rng=None, gap_update="displacement"):
    """Port of idm_replay.simulate_pair / idm_ar1_replay.simulate_pair (float64).

    Returns dict with the simulated speed/gap series. `gap_update`: 'displacement' (replay: leader
    x_lead[i+1]-x_lead[i]) or 'next_leader_speed' (calibration rollout in idm.py: dt*v_lead[i+1])."""
    pair = pair.sort_values("t").reset_index(drop=True)
    times = pair["t"].to_numpy(float)
    rec_v, rec_gap = pair["v"].to_numpy(float), pair["gap"].to_numpy(float)
    lx, lv = pair["x_lead"].to_numpy(float), pair["v_lead"].to_numpy(float)
    s0i, fi, ei = _time_index(times, window_start), _time_index(times, t_fall), _time_index(times, search_end)
    if not s0i < fi <= ei:
        raise ValueError("Expected window_start < t_fall <= foll_search_end.")
    n = ei - s0i + 1
    v, g = np.empty(n), np.empty(n)
    v[0], g[0] = max(float(rec_v[s0i]), 0.0), float(rec_gap[s0i])
    xi = 0.0
    if rng is not None:
        xi = float(rng.normal(0.0, sigma / np.sqrt(1.0 - rho ** 2)))
    nonpos = int(g[0] <= 0.0)
    for j in range(n - 1):
        i = s0i + j
        speed, gap = v[j], g[j]
        dv = lv[i] - speed
        acc = idm_acc_scalar(gap, speed, dv, p) + xi
        nxt = max(0.0, speed + acc * DT)
        if gap_update == "displacement":
            ngap = gap + (lx[i + 1] - lx[i]) - nxt * DT
        else:
            ngap = gap + (lv[i + 1] - nxt) * DT
        v[j + 1], g[j + 1] = nxt, ngap
        if ngap <= 0.0:
            nonpos += 1
        if rng is not None:
            xi = rho * xi + float(rng.normal(0.0, sigma))
    fl, el = fi - s0i, ei - s0i
    low = float(v[fl:el + 1].min())
    start = float(foll_start) if start_level == "recorded" else float(v[:fl].mean())
    return {"v": v, "gap": g, "min_speed": low, "start": start, "nonpositive_gaps": nonpos,
            "fall_idx": fl, "end_idx": el}


def pair_groups(pairs: pd.DataFrame) -> dict:
    return {k: g for k, g in pairs.groupby(["run_id", "file", "position", "controller_type"], sort=False,
                                           observed=True)}


def _group_key(ev):
    return (str(ev["run_id"]), str(ev["file"]), int(ev["position"]), str(ev["controller_type"]))


def _norm_groups(groups: dict) -> dict:
    return {(str(a), str(b), int(c), str(d)): g for (a, b, c, d), g in groups.items()}


def subhi_idm_dhat(test: pd.DataFrame, groups: dict, idm: dict, start_level="recorded", gap_update="displacement"):
    """D_hat per test pair via the port of Subhi's idm_replay (recorded follower start level by default)."""
    out = []
    for _, ev in test.iterrows():
        p = idm[str(ev["controller_type"])]["parameters"]
        r = subhi_simulate_pair(groups[_group_key(ev)], ev["window_start"], ev["t_fall"], ev["foll_search_end"], p,
                                start_level=start_level, foll_start=ev["foll_start"], gap_update=gap_update)
        out.append((r["start"] - r["min_speed"]) / float(ev["lead_depth"]))
    return np.array(out)


def subhi_ar1_dhat(test: pd.DataFrame, groups: dict, idm: dict, ar1: dict, seeds=range(20)):
    """Port of idm_ar1_replay: rng = default_rng(SeedSequence([seed, row_number])), row_number over test rows."""
    ev_rows = list(test.iterrows())
    mat = np.full((len(ev_rows), len(list(seeds))), np.nan)
    for rn, (_, ev) in enumerate(ev_rows):
        t = str(ev["controller_type"])
        for si, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([seed, rn]))
            r = subhi_simulate_pair(groups[_group_key(ev)], ev["window_start"], ev["t_fall"], ev["foll_search_end"],
                                    idm[t]["parameters"], start_level="recorded", foll_start=ev["foll_start"],
                                    rho=float(ar1[t]["rho"]), sigma=float(ar1[t]["sigma"]), rng=rng)
            mat[rn, si] = (r["start"] - r["min_speed"]) / float(ev["lead_depth"])
    return mat


# ------------------------------------------------------------------ calibration objective check
def training_rollout_rmse(train: pd.DataFrame, p: dict, gap_update: str) -> float:
    """Pooled speed RMSE of the idm.py rollout over regular training chunks (stored value: 'speed_rmse')."""
    sq, n = 0.0, 0
    for _, g in train.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        g = g.sort_values("t").reset_index(drop=True)
        if len(g) < 2 or not np.allclose(np.diff(g["t"].to_numpy(float)), DT, atol=0.02):
            continue
        vals = g[["gap", "v", "v_lead", "x_lead"]].to_numpy(float)
        if not np.isfinite(vals).all():
            continue
        gap, v = float(vals[0, 0]), max(float(vals[0, 1]), 0.0)
        for i in range(len(vals) - 1):
            nxt = max(0.0, v + idm_acc_scalar(gap, v, vals[i, 2] - v, p) * DT)
            if gap_update == "displacement":
                gap = gap + (vals[i + 1, 3] - vals[i, 3]) - nxt * DT
            else:
                gap = gap + (vals[i + 1, 2] - nxt) * DT
            v = nxt
            sq += (nxt - vals[i + 1, 1]) ** 2
            n += 1
    return math.sqrt(sq / n)


# ------------------------------------------------------------------ AR(1) conventions
def ar1_conventions(ar1: dict) -> list[dict]:
    rows = []
    for t in TYPES:
        rho, s = float(ar1[t]["rho"]), float(ar1[t]["sigma"])
        stat = s / math.sqrt(1.0 - rho * rho)
        rows.append({
            "controller_type": t, "rho": rho,
            "subhi_sigma_stored": s, "subhi_sigma_meaning": "innovation SD (Q=[[0,0],[0,sigma^2]]; xi_{t+1}=rho*xi_t+N(0,sigma))",
            "subhi_stationary_sd": stat,
            "siddharth_sigma_meaning": "stationary SD (baseline4.py: sigma_stationary=sigma; innovation=sigma*sqrt(1-rho^2))",
            "if_subhi_sigma_fed_to_canonical_replay_as_stationary_effective_innovation": s * math.sqrt(1.0 - rho * rho),
            "noise_underestimate_factor_if_misread": math.sqrt(1.0 - rho * rho),
            "innovation_lower_bound_0.03_distance": s - 0.03,
            "subhi_rho_bounds": [0.80, 0.99999], "subhi_sigma_innovation_bounds": [0.03, 0.30],
            "siddharth_rho_bounds": [0.0, 0.9999], "siddharth_log_sigma_stationary_bounds": [-8.0, 3.0],
        })
    return rows


def run(pairs: pd.DataFrame, events: pd.DataFrame, datasets: dict | None = None, n_boot_free: bool = True) -> dict:
    idm, ar1 = load_params()
    test = events[events.split == "test"].reset_index(drop=True)
    groups = _norm_groups(pair_groups(pairs))
    stored3 = pd.read_csv(SUB_MODELS / "baseline3_idm" / "baseline3_dhat_amendment3_test.csv")
    stored4 = pd.read_csv(SUB_MODELS / "baseline4_idm_ar1" / "baseline4_dhat_amendment3_test.csv")
    st3 = test[["event_id", "position"]].merge(stored3[["event_id", "position", "Dhat"]], on=["event_id", "position"],
                                              how="left", validate="one_to_one").Dhat.to_numpy(float)
    st4 = test[["event_id", "position"]].merge(stored4, on=["event_id", "position"], how="left",
                                              validate="one_to_one")
    y = test.D.to_numpy(float)

    # canonical replays of Subhi's IDM parameters
    can32 = replay_events(IDMSystem(idm, np.float32), pairs, test, dtype=np.float32)
    can64 = replay_events(IDMSystem(idm, np.float64), pairs, test, dtype=np.float64)
    port_rec = subhi_idm_dhat(test, groups, idm, "recorded")
    port_sim = subhi_idm_dhat(test, groups, idm, "simulated")
    port_calib = subhi_idm_dhat(test, groups, idm, "recorded", gap_update="next_leader_speed")

    def mk(a, b):
        d = np.abs(a - b)
        return {"max_abs_diff": float(np.nanmax(d)), "mean_abs_diff": float(np.nanmean(d)),
                "spearman_of_the_two": spearman(a, b)}

    def sc(a):
        return {"spearman_vs_D": spearman(a, y), "mae_vs_D": float(np.mean(np.abs(a - y)))}

    variants = {
        "stored_subhi_baseline3": st3,
        "port_subhi_idm_replay_float64_recorded_start": port_rec,
        "port_subhi_float64_simulated_start_level": port_sim,
        "canonical_replay_np_float64": can64.D_hat.to_numpy(float),
        "canonical_replay_np_float32": can32.D_hat.to_numpy(float),
        "port_subhi_with_calibration_gap_update": port_calib,
    }
    table = {k: sc(v) for k, v in variants.items()}
    cmp = {
        "port_vs_stored (should be ~0: validates the port)": mk(port_rec, st3),
        "canonical_f32_vs_stored": mk(variants["canonical_replay_np_float32"], st3),
        "attribution_start_level (port recorded-start vs port simulated-start)": mk(port_rec, port_sim),
        "attribution_update_formulation (port simulated-start f64 vs canonical f64)": mk(port_sim, variants["canonical_replay_np_float64"]),
        "attribution_precision (canonical f64 vs canonical f32)": mk(variants["canonical_replay_np_float64"], variants["canonical_replay_np_float32"]),
        "attribution_calibration_gap_update (port recorded vs port with idm.py gap update)": mk(port_rec, port_calib),
    }
    # AR(1) port validation against the stored per-seed D_hat
    mat = subhi_ar1_dhat(test, groups, idm, ar1)
    seed_cols = [f"Dhat_seed_{k}" for k in range(20)]
    st_mat = st4[seed_cols].to_numpy(float)
    ar1_port = {"max_abs_diff_per_seed_matrix": float(np.nanmax(np.abs(mat - st_mat))),
                "max_abs_diff_of_mean": float(np.nanmax(np.abs(mat.mean(1) - st4["Dhat"].to_numpy(float)))),
                "n_pairs": int(len(mat)), "n_seeds": 20}
    # canonical-noise replay with converted (stationary) sigma, and the misread (innovation-as-stationary) variant
    conv = {t: {"rho": float(ar1[t]["rho"]), "sigma": float(ar1[t]["sigma"]) / math.sqrt(1 - float(ar1[t]["rho"]) ** 2)}
            for t in TYPES}
    mis = {t: {"rho": float(ar1[t]["rho"]), "sigma": float(ar1[t]["sigma"])} for t in TYPES}
    sysm = IDMSystem(idm, np.float32)
    res_conv = np.stack([replay_events(sysm, pairs, test, noise=conv, seed=s).D_hat.to_numpy(float) for s in range(20)])
    res_mis = np.stack([replay_events(sysm, pairs, test, noise=mis, seed=s).D_hat.to_numpy(float) for s in range(20)])
    ar1_variants = {
        "stored_subhi_baseline4_mean_of_20": st4["Dhat"].to_numpy(float),
        "canonical_noise_converted_stationary_sigma_mean_of_20": res_conv.mean(0),
        "canonical_noise_innovation_sigma_misread_as_stationary_mean_of_20": res_mis.mean(0),
    }
    ar1_scores = {k: {**sc(v), "n_nonfinite": int((~np.isfinite(v)).sum())} for k, v in ar1_variants.items()}

    # calibration objective check (needs Subhi's training data)
    calib = {}
    if datasets is not None:
        for t in TYPES:
            p = idm[t]["parameters"]
            calib[t] = {"stored_speed_rmse": idm[t]["speed_rmse"],
                        "recomputed_calibration_update": training_rollout_rmse(datasets[t].train, p, "next_leader_speed"),
                        "recomputed_replay_displacement_update": training_rollout_rmse(datasets[t].train, p, "displacement"),
                        "parameters_at_bound": idm[t]["parameters_at_bound"]}
    # speed-trajectory divergence between the two gap updates on the test windows
    div = []
    for _, ev in test.iterrows():
        p = idm[str(ev["controller_type"])]["parameters"]
        g = groups[_group_key(ev)]
        a = subhi_simulate_pair(g, ev["window_start"], ev["t_fall"], ev["foll_search_end"], p, "recorded", ev["foll_start"])
        b = subhi_simulate_pair(g, ev["window_start"], ev["t_fall"], ev["foll_search_end"], p, "recorded", ev["foll_start"],
                                gap_update="next_leader_speed")
        div.append((float(np.abs(a["v"] - b["v"]).max()), float(np.abs(a["gap"] - b["gap"]).max())))
    div = np.array(div)
    return {
        "idm_parameters_source": "src_main Results/models/baseline3_idm/idm_parameters.json",
        "idm_variant_scores_test_pooled": table, "idm_variant_comparisons": cmp,
        "ar1_port_validation_vs_stored_per_seed": ar1_port, "ar1_variant_scores_test_pooled": ar1_scores,
        "ar1_conventions": ar1_conventions(ar1),
        "calibration_objective_check": calib,
        "gap_update_divergence_on_test_windows": {
            "max_abs_speed_diff_mps": float(div[:, 0].max()), "max_abs_gap_diff_m": float(div[:, 1].max()),
            "mean_max_abs_gap_diff_m": float(div[:, 1].mean())},
        "canonical_replay_idm_flags": {
            "float32": {"n_failed": int(can32.failed.sum()), "n_non_positive_gap": int(can32.non_positive_gap.sum()),
                        "n_still_falling": int(can32.still_falling.sum())},
            "float64": {"n_failed": int(can64.failed.sum()), "n_non_positive_gap": int(can64.non_positive_gap.sum()),
                        "n_still_falling": int(can64.still_falling.sum())}},
        "subhi_still_falling_flag_definition": "linear-trend slope < 0 over the last <=5 s of the simulated series "
                                               "(NOT the dip_rules strict-end-below-all-earlier test); reported 37/84 for IDM, 82/84 pairs "
                                               "with >=1 seed for AR(1)",
        "_arrays": {"stored3": st3, "canon32": variants["canonical_replay_np_float32"]},
        "no_stored_monotone_replay": "Subhi stored NO D_hat or replay output for the 15 monotone checkpoints "
                                     "(Results/models/baseline5_cf_stability_mlp holds only .pt and training-history .csv).",
    }
