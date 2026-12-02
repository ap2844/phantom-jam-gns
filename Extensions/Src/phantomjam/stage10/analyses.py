"""Analysis-only items (no fitting): AR(1) replay (C1), D noise ceiling (E1), margin readout / benchmarks (E3, D1/D3, D2),
position check (A2). Everything writes CSV / JSON under <out>/<item>/ ; nothing here trains."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.dip_rules import car_dip_rule
from phantomjam.stage0.common import TYPES
from phantomjam.stage0.replay_np import event_series
from phantomjam.stage10 import evalcore as E
from phantomjam.stage10 import margins as M
from phantomjam.stage10 import train as T

KEY = E.KEY


def _req(events: pd.DataFrame) -> pd.DataFrame:
    return events[events.scored.astype(bool) & events.D.notna()]


def _mae(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else float("nan")


# ------------------------------------------------------------------ C1: AR(1) replay of V-ft
def residual_ar1_by_type(entry, root, seed, arr) -> dict:
    """Per controller type (rho, sigma) from the dev-row residuals of the vehicle nets (lag-1 within contiguous chunks)."""
    out = {}
    for c in TYPES:
        nets = E.load_slots(entry, root, c, seed)
        if nets is None:
            return {}
        fr = pd.concat([arr[c].train_frame, arr[c].val_frame]).sort_values(["run_id", "chunk_id", "t"])
        pred = np.full(len(fr), np.nan)
        for k, net in nets.items():
            m = (fr["follower_vehicle"].astype(str) == k[0]).to_numpy()
            if m.any():
                pred[m] = net(fr.loc[m, ["gap", "dv", "v"]].to_numpy(np.float32))
        r = fr["a"].to_numpy(float) - pred
        g = fr.groupby(["run_id", "chunk_id"], observed=True).ngroup().to_numpy()
        t = fr["t"].to_numpy(float)
        same = (g[1:] == g[:-1]) & (np.abs(np.diff(t) - 0.1) < 0.02) & np.isfinite(r[1:]) & np.isfinite(r[:-1])
        rho = float(np.sum(r[1:][same] * r[:-1][same]) / np.sum(r[:-1][same] ** 2))
        out[c] = {"rho": float(np.clip(rho, -0.99, 0.99)), "sigma": float(np.sqrt(np.nanmean(r ** 2))), "n_pairs": int(same.sum())}
    return out


def run_ar1(item: dict, out: Path, roots: dict, pairs, events, arr, notes: list):
    seeds = item.get("seeds", [0, 1, 2, 3, 4])
    draws = int(item.get("draws", 100))
    entry = {"id": item.get("ref_run", "V-ft"), "key": "follower"}
    root = Path(roots[item.get("ref_src", "stage6")])
    evs = events.reset_index(drop=True)
    masks = {sp_: evs.split.isin(s_).to_numpy() & evs.scored.astype(bool).to_numpy() & evs.D.notna().to_numpy()
             for sp_, s_ in (("dev", ["train", "val"]), ("test", ["test"]))}
    D_true = evs.D.to_numpy(float)
    rows, params, all_det, all_draw = [], {}, [], []
    for s in seeds:
        parts = {c: E.load_slots(entry, root, c, s) for c in TYPES}
        if any(v is None for v in parts.values()):
            notes.append(f"AR1: V-ft seed {s} missing in {root}")
            continue
        sysm = E.build_system("follower", parts)
        det = E.replay_keyed(sysm, pairs, evs, "follower").D_hat.to_numpy(float)
        noise = residual_ar1_by_type(entry, root, s, arr)
        params[str(s)] = noise
        dh = np.empty((draws, len(evs)))
        for d in range(draws):
            dh[d] = E.replay_keyed(sysm, pairs, evs, "follower", noise=noise, seed=1000 * (s + 1) + d).D_hat.to_numpy(float)
        all_det.append(det)
        all_draw.append(dh)
        rows += _ar1_rows(f"seed{s}", det, dh, masks, D_true)
    if all_det:
        det = np.mean(all_det, 0)
        dh = np.mean(all_draw, 0)             # draw d of every seed averaged (seed ensemble of the stochastic replay)
        rows += _ar1_rows("ensemble", det, dh, masks, D_true)
    d = out / item["id"]
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "ar1_summary.csv", index=False)
    (d / "ar1_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")


def _ar1_rows(label, det, dh, masks, D_true):
    rows = []
    for sp_, m in masks.items():
        y = D_true[m]
        per = np.array([E.sp(dh[i][m], y) for i in range(len(dh))])
        mean_d, med_d = np.nanmean(dh, 0), np.nanmedian(dh, 0)
        rows.append({"model": label, "split": sp_, "n_draws": len(dh), "n_pairs": int(m.sum()),
                     "spearman_det": E.sp(det[m], y), "spearman_per_draw_mean": float(np.nanmean(per)),
                     "spearman_per_draw_sd": float(np.nanstd(per)), "spearman_per_draw_min": float(np.nanmin(per)),
                     "spearman_per_draw_max": float(np.nanmax(per)), "spearman_mean_Dhat": E.sp(mean_d[m], y),
                     "spearman_median_Dhat": E.sp(med_d[m], y), "mae_det": _mae(det[m], y), "mae_mean_Dhat": _mae(mean_d[m], y),
                     "bias_mean_minus_det": float(np.nanmean(mean_d[m] - det[m])),
                     "nan_draw_frac": float(np.mean(~np.isfinite(dh[:, m])))})
    return rows


# ------------------------------------------------------------------ E1: D noise ceiling
def run_ceiling(item: dict, out: Path, pairs, events, notes: list):
    n_draw = int(item.get("draws", 200))
    sig = float(item.get("sigma_mps", 0.02))
    rng = np.random.default_rng(int(item.get("seed", 0)))
    evs = _req(events).reset_index(drop=True)
    recs = []
    for _, ev in evs.iterrows():
        try:
            f = event_series(pairs, ev)
            t = f.t.to_numpy(float)
            v, vl = f.v.to_numpy(float), f.v_lead.to_numpy(float)
            kf = int(np.argmin(abs(t - ev.t_fall)))
            ka = int(np.argmin(abs(t - float(ev.t_arr3))))
            n = len(v)

            def depth(x):
                return float(car_dip_rule(x, np.isfinite(x), 0, kf, ka, n - 1, n - 1, "R2")["depth"])
            recs.append({"ev": ev, "v": v, "vl": vl, "dep": depth, "d0": depth(v), "l0": depth(vl)})
        except (ValueError, KeyError):
            continue
    if len(recs) < 5:
        notes.append("ceiling: fewer than 5 usable events")
        return
    meta = pd.DataFrame([{"event_id": r["ev"].event_id, "pair_id": r["ev"].pair_id, "split": r["ev"].split, "D": r["ev"].D,
                          "D_v3": r["ev"].get("D_v3", np.nan), "D_recomputed": r["d0"] / r["ev"].lead_depth} for r in recs])
    masks = {"dev": meta.split.isin(["train", "val"]).to_numpy(), "test": (meta.split == "test").to_numpy(),
             "all": np.ones(len(meta), bool)}

    def sets_for(sg):
        Dn = np.full((n_draw, len(recs)), np.nan)
        for d in range(n_draw):
            for j, r in enumerate(recs):
                try:
                    df_ = r["dep"](r["v"] + sg * rng.standard_normal(len(r["v"])))
                    dl_ = r["dep"](r["vl"] + sg * rng.standard_normal(len(r["vl"])))
                    Dn[d, j] = (df_ / r["ev"].lead_depth) * (r["l0"] / dl_)
                except (ValueError, ZeroDivisionError):
                    pass
        out_ = {}
        for name, m in masks.items():
            y = meta.D.to_numpy(float)[m]
            half = n_draw // 2
            rel = [E.sp(Dn[2 * k][m], Dn[2 * k + 1][m]) for k in range(half)]
            direct = [E.sp(Dn[k][m], y) for k in range(n_draw)]
            v3 = meta.D_v3.to_numpy(float)[m]
            s3 = E.sp(v3, y)
            out_[name] = {"n": int(m.sum()), "test_retest_spearman_mean": float(np.nanmean(rel)),
                          "ceiling_sqrt_reliability": float(np.sqrt(max(np.nanmean(rel), 0.0))),
                          "spearman_D_vs_noisy_D_mean": float(np.nanmean(direct)),
                          "spearman_D_vs_noisy_D_p05": float(np.nanquantile(direct, 0.05)),
                          "rule_sensitivity_spearman_D_vs_Dv3": s3, "rule_sensitivity_mae_D_vs_Dv3": _mae(v3, y),
                          "rule_sensitivity_ceiling": float(np.sqrt(max(s3, 0.0))) if np.isfinite(s3) else float("nan")}
        return out_

    res = {"sigma_mps": sig, "n_draws": n_draw, "recompute_max_abs_diff": float(np.nanmax(np.abs(meta.D - meta.D_recomputed))),
           "recompute_median_abs_diff": float(np.nanmedian(np.abs(meta.D - meta.D_recomputed))), "sets": sets_for(sig), "extra": {}}
    for sg in item.get("sigma_extra", []):          # sensitivity to larger measurement noise (the 2 cm/s OXTS figure is the base case)
        res["extra"][str(sg)] = sets_for(float(sg))
    d = out / item["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "ceiling.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ margins (D1/D3, D2, E3)
def _model_nets(m: dict, roots: dict, c: str, seed: int):
    """{vehicle or 'type': BoundNet} for one margin-model spec or None."""
    root = Path(roots[m["src"]])
    if m.get("per", "type") == "type":
        d = T.run_dir(root, m["run"], f"{c}_seed{seed}")
        return {"type": T.load_g(d, m.get("ckpt", "sel"))} if T.is_complete(d) else None
    keys = T.slot_keys("follower")
    ds = {k[0]: T.run_dir(root, m["run"], T.slot_name(c, k, seed)) for k in keys}
    return {k: T.load_g(d, m.get("ckpt", "sel")) for k, d in ds.items()} if all(T.is_complete(d) for d in ds.values()) else None


def margin_table(models: list, roots: dict, arr: dict, seeds: list, notes: list) -> pd.DataFrame:
    rows = []
    bins = {c: M.support_bins(arr[c].train_frame) for c in TYPES}
    for m in models:
        for s in seeds:
            for c in TYPES:
                nets = _model_nets(m, roots, c, s)
                if nets is None:
                    notes.append(f"margin: {m['label']} {m.get('ckpt', 'sel')} seed {s} {c} missing")
                    continue
                for veh, net in nets.items():
                    for r in M.margin_rows(net, bins[c]):
                        rows.append({"model": m["label"], "ckpt": m.get("ckpt", "sel"), "seed": s, "controller": c,
                                     "vehicle": veh, **r})
    return pd.DataFrame(rows)


def event_margin_rows(m: dict, roots: dict, arr: dict, seeds: list, pairs, events, preds: dict) -> list:
    """D2: margin class (m >= 0 stable) vs replayed D_hat class (D_hat <= 1 stable) vs true D class on TEST pairs.
    preds: {seed: prediction frame of this model/ckpt}. Type-level nets only."""
    test = _req(events[events.split == "test"]).reset_index(drop=True)
    rows = []
    for s in seeds:
        if s not in preds:
            continue
        mar = np.full(len(test), np.nan)
        for c in TYPES:
            nets = _model_nets(m, roots, c, s)
            if nets is None:
                continue
            net = nets["type"]
            for i in np.where((test.controller_type.astype(str) == c).to_numpy())[0]:
                rng_ = M.support_at_speed(arr[c].train_frame, float(test.v_prefall.iloc[i]))
                r = M.margin_at(net, float(test.v_prefall.iloc[i]), *rng_) if rng_ else None
                mar[i] = r["margin"] if r else np.nan
        j = test[KEY].merge(preds[s][KEY + ["D_hat"]], on=KEY, how="left")
        dh = j.D_hat.to_numpy(float)
        ok = np.isfinite(mar) & np.isfinite(dh)
        stable_m = mar >= 0
        rows.append({"model": m["label"], "ckpt": m.get("ckpt", "sel"), "seed": s, "n_test_pairs": len(test), "n_with_margin": int(ok.sum()),
                     "disagree_margin_vs_Dhat": float(np.mean(stable_m[ok] != (dh[ok] <= 1.0))) if ok.any() else np.nan,
                     "disagree_margin_vs_D": float(np.mean(stable_m[ok] != (test.D.to_numpy(float)[ok] <= 1.0))) if ok.any() else np.nan,
                     "margin_stable_share": float(np.mean(stable_m[ok])) if ok.any() else np.nan,
                     "Dhat_stable_share": float(np.mean(dh[ok] <= 1.0)) if ok.any() else np.nan})
    return rows


# ------------------------------------------------------------------ A2: position check
def position_check(pairs, events) -> dict:
    g = (pairs[["run_id", "position", "follower_vehicle"]].astype({"run_id": str, "follower_vehicle": str})
         .drop_duplicates())
    orders = {r: tuple(x.sort_values("position").follower_vehicle) for r, x in g.groupby("run_id")}
    distinct = sorted({o for o in orders.values()})
    pos_of = g.groupby("follower_vehicle").position.nunique().to_dict()
    ev = events.assign(follower_vehicle=events.follower_vehicle.astype(str), leader_vehicle=events.leader_vehicle.astype(str))
    ct = pd.crosstab(ev.follower_vehicle, ev.position)
    lt = pd.crosstab(ev.follower_vehicle, ev.leader_vehicle)
    return {"n_runs": len(orders), "n_distinct_orders": len(distinct), "orders": [list(o) for o in distinct],
            "positions_per_vehicle": {k: int(v) for k, v in pos_of.items()},
            "vehicle_position_independent_testable": bool(len(distinct) > 1 and min(pos_of.values()) > 1),
            "events_follower_x_position": ct.to_dict(), "events_follower_x_leader": lt.to_dict(),
            "n_leader_vehicles": int(ev.leader_vehicle.nunique())}

