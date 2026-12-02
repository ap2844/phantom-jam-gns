"""Benchmark 5, chain-mode replay (EXPLORATORY, post hoc). Definitions: Docs/chain_mode_plan.md.

    python -m phantomjam.chain gate   # pair mode must reproduce the stored D-hat (simulated start)
    python -m phantomjam.chain run    # chain mode -> Results/chain/

Each follower follows the SIMULATED car ahead (position 2 follows the recorded platoon leader).
Nothing is trained, fitted or tuned. Needs Data/processed/astazero/{pairs,events_v4}.parquet.

Two state arithmetics, each the one of a model's own stored pair-mode replay:
  "abs32"  float32 speed and absolute positions (Extensions .../stage0/replay_np.py);
  "gap64"  float32 network input, float64 speed and gap (phantomjam.version_replay).
In both, the gap of a car changes by the distance travelled by the car ahead minus its own. The car
ahead is either recorded (distance from x_lead, as in pair mode, or integrated as dt * v_lead) or
another simulated row (distance dt * its simulated speed after the step).
"""
from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import resolve
from .dip_rules import car_dip_rule
from .evaluate import event_structure, resample_rows, spearman
from .ext_models import MODELS, make_law

DT = 0.1
POSITIONS = (2, 3, 4, 5)
KEY = ["event_id", "pair_id"]
OUT = "Results/chain"
CHAIN_MODELS = ("V-ft", "cf-V-ft", "U-roll", "IDM-veh", "B5reg", "main")
GATE_MODELS = ("V-ft", "cf-V-ft", "U-roll", "B5reg", "main")
REGENERATED = ("U-ft", "IDM-type", "IDM-veh")
ARITHMETIC = {m: "gap64" if MODELS[m][0] == "torch" else "abs32" for m in MODELS}
LABEL = {"B5reg": "registered B5", "main": "main model"}
TOL = 1e-6


def name(model: str) -> str:
    return LABEL.get(model, model)


# ---------------------------------------------------------------- data
@dataclass
class Batch:
    """Rows are cars. Arrays are padded to the longest series with their last value.

    pred[i] is the row whose simulated car is ahead of row i, or -1 for the recorded leader.
    leader: how a recorded car ahead advances, "x_lead" (positions from the pair table, pair mode) or
    "integrated" (dt * v_lead after the step, chain mode)."""
    meta: pd.DataFrame
    series: list
    v_lead: np.ndarray
    x_lead: np.ndarray
    v0: np.ndarray
    gap0: np.ndarray
    lengths: np.ndarray
    pred: np.ndarray
    leader: str = "x_lead"


def car_series(groups: dict, run_id: str, position: int, start: float, end: float) -> pd.DataFrame:
    """The car's pair rows on [start, end]; raises unless they cover it on an unbroken 0.1 s grid."""
    g = groups.get((str(run_id), int(position)))
    if g is None:
        raise ValueError("no pair rows")
    f = g[(g.t >= start - 1e-5) & (g.t <= end + 1e-5)].sort_values("t").drop_duplicates("t")
    t = f.t.to_numpy(float)
    if len(t) < 2 or abs(t[0] - start) > 1e-4 or abs(t[-1] - end) > 1e-4:
        raise ValueError("recorded replay boundary missing from pair table")
    if not np.allclose(np.diff(t), DT, atol=1e-5):
        raise ValueError("recorded replay contains a time-grid gap")
    return f


def group_pairs(pairs: pd.DataFrame) -> dict:
    return {(str(r), int(p)): g for (r, p), g in pairs.groupby(["run_id", "position"], observed=True, sort=False)}


def make_batch(meta: pd.DataFrame, series: list, pred, leader: str = "x_lead") -> Batch:
    n, length = len(series), max(map(len, series))
    vl, xl = np.zeros((n, length)), np.zeros((n, length))
    for i, f in enumerate(series):
        for arr, col in ((vl, "v_lead"), (xl, "x_lead")):
            arr[i, :len(f)] = f[col].to_numpy(float)
            arr[i, len(f):] = arr[i, len(f) - 1]
    return Batch(meta.reset_index(drop=True), series, vl, xl,
                 np.array([float(f.v.iloc[0]) for f in series]),
                 np.array([float(f.gap.iloc[0]) for f in series]),
                 np.array([len(f) for f in series]), np.asarray(pred, dtype=np.int64), leader)


def pair_batch(groups: dict, events: pd.DataFrame) -> Batch:
    """Every car behind its recorded leader, each to its own foll_search_end (rows without data dropped)."""
    keep, series = [], []
    for i, ev in events.reset_index(drop=True).iterrows():
        try:
            series.append(car_series(groups, ev.run_id, ev.position, float(ev.window_start),
                                     float(ev.foll_search_end)))
            keep.append(i)
        except ValueError:
            continue
    meta = events.reset_index(drop=True).iloc[keep]
    return make_batch(meta, series, np.full(len(series), -1))


def chain_batch(groups: dict, test: pd.DataFrame) -> tuple[Batch, list]:
    """Platoons of positions 2 to 5, all to the latest foll_search_end. Returns (batch, excluded)."""
    meta, series, pred, excluded = [], [], [], []
    for eid, g in test.groupby("event_id", sort=True, observed=True):
        g = g.sort_values("position")
        try:
            if tuple(int(p) for p in g.position) != POSITIONS:
                raise ValueError(f"positions {tuple(int(p) for p in g.position)}, not 2 to 5")
            if np.ptp(g.window_start.to_numpy(float)) > 1e-5:
                raise ValueError("window_start differs within the event")
            start, end = float(g.window_start.iloc[0]), float(g.foll_search_end.max())
            rows = [car_series(groups, ev.run_id, ev.position, start, end) for _, ev in g.iterrows()]
        except ValueError as exc:
            excluded.append({"event_id": eid, "reason": str(exc)})
            continue
        base = len(series)
        series += rows
        pred += [-1, base, base + 1, base + 2]
        meta.append(g)
    return make_batch(pd.concat(meta), series, pred, leader="integrated"), excluded


# ---------------------------------------------------------------- simulation
def simulate(law, batch: Batch, arithmetic: str, leader: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(v, gap) arrays (rows, samples). leader overrides batch.leader (how a RECORDED car ahead advances)."""
    leader = leader or batch.leader
    if leader not in ("x_lead", "integrated"):
        raise ValueError(leader)
    chained = batch.pred >= 0
    ahead = np.where(chained, batch.pred, 0)
    from_table = ~chained & (leader == "x_lead")
    n, length = batch.v_lead.shape
    if arithmetic == "abs32":
        f32 = np.float32
        vl, xl, dt = batch.v_lead.astype(f32), batch.x_lead.astype(f32), f32(DT)
        v = batch.v0.astype(f32)
        x = (batch.x_lead[:, 0] - batch.gap0).astype(f32)
        x_ahead = xl[:, 0].copy()           # position of the car ahead, in this car's own frame
        vv, gg = np.empty((n, length), f32), np.empty((n, length), f32)
        vv[:, 0], gg[:, 0] = v, x_ahead - x
        for k in range(length - 1):
            va = np.where(chained, v[ahead], vl[:, k])
            a = np.asarray(law(np.stack((x_ahead - x, va - v, v), axis=1))).astype(f32)
            v = np.maximum(v + dt * a, f32(0)).astype(f32)
            x = (x + dt * v).astype(f32)
            va_new = np.where(chained, v[ahead], vl[:, k + 1])
            x_ahead = np.where(from_table, xl[:, k + 1], (x_ahead + dt * va_new).astype(f32))
            vv[:, k + 1], gg[:, k + 1] = v, x_ahead - x
        return vv, gg
    if arithmetic == "gap64":
        vl, xl = batch.v_lead, batch.x_lead
        v, gap = np.maximum(batch.v0, 0.0), batch.gap0.copy()
        vv, gg = np.empty((n, length)), np.empty((n, length))
        vv[:, 0], gg[:, 0] = v, gap
        for k in range(length - 1):
            va = np.where(chained, v[ahead], vl[:, k])
            a = np.asarray(law(np.stack((gap, va - v, v), axis=1).astype(np.float32)), dtype=np.float64)
            v = np.maximum(v + a * DT, 0.0)
            va_new = np.where(chained, v[ahead], vl[:, k + 1])
            step = np.where(from_table, xl[:, k + 1] - xl[:, k], va_new * DT)
            gap = gap + step - v * DT
            vv[:, k + 1], gg[:, k + 1] = v, gap
        return vv, gg
    raise ValueError(arithmetic)


def score_car(v: np.ndarray, t: np.ndarray, t_fall: float, t_arr3: float, lead_depth: float) -> dict:
    """The v4 dip (rule R2) on a simulated speed series, start level from the same series."""
    kf, ka = int(np.argmin(abs(t - t_fall))), int(np.argmin(abs(t - t_arr3)))
    dip = car_dip_rule(v, np.isfinite(v), 0, kf, ka, len(v) - 1, len(v) - 1, "R2")
    return {"depth": float(dip["depth"]), "D_hat": float(dip["depth"] / lead_depth),
            "still_falling": bool(dip["still_falling"])}


def replay(model: str, seed: int, batch: Batch, arithmetic: str | None = None,
           leader: str | None = None) -> pd.DataFrame:
    """One row per car: D-hat, simulated depth, non-positive gap flag and trajectory errors."""
    law = make_law(model, seed, batch.meta.controller_type.astype(str), batch.meta.follower_vehicle.astype(str))
    vv, gg = simulate(law, batch, arithmetic or ARITHMETIC[model], leader)
    rows = []
    for i, ev in batch.meta.iterrows():
        f, n_sim = batch.series[i], int(batch.lengths[i])
        t = f.t.to_numpy(float)
        own = int(np.argmin(abs(t - float(ev.foll_search_end)))) + 1
        v, gap = vv[i, :n_sim], gg[i, :n_sim]
        r = {"event_id": ev.event_id, "pair_id": int(ev.pair_id), "position": int(ev.position),
             "non_positive_gap": bool(np.any(gap <= 0)), "min_gap": float(gap.min()),
             "speed_rmse": float(np.sqrt(np.mean((v - f.v.to_numpy()) ** 2))),
             "gap_rmse": float(np.sqrt(np.mean((gap - f.gap.to_numpy()) ** 2)))}
        if not (np.isfinite(v).all() and np.isfinite(gap).all()):
            raise RuntimeError(f"{model} seed {seed}: non-finite simulated state in {ev.event_id}")
        r.update(score_car(v[:own], t[:own], float(ev.t_fall), float(ev.t_arr3), float(ev.lead_depth)))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- real data
def load_data():
    pairs = pd.read_parquet(resolve("Data/processed/astazero/pairs.parquet"))
    events = pd.read_parquet(resolve("Data/processed/astazero/events_v4.parquet")).reset_index(drop=True)
    events["pair_id"] = events["pair_id"].astype(int)
    test = events[events.split.eq("test") & events.scored.astype(bool) & events.D.notna()].reset_index(drop=True)
    return group_pairs(pairs), events, test


def pair_events(model: str, events: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """The event rows of a model's stored pair-mode replay: the Extensions replays ran all 236 rows in
    one batch, the float64 replay of B5 and the main model the 84 test rows."""
    return events if ARITHMETIC[model] == "abs32" else test


def pair_predictions(models, groups, events, test, leader: str = "x_lead") -> pd.DataFrame:
    """Long table (model, seed, car) of pair-mode replays, restricted to the 84 test pairs."""
    out, batches = [], {}
    for model in models:
        kind = ARITHMETIC[model]
        if kind not in batches:
            batches[kind] = pair_batch(groups, pair_events(model, events, test))
        for seed in MODELS[model][2]:
            r = replay(model, seed, batches[kind], leader=leader)
            r = test[KEY].merge(r, on=KEY, how="left", validate="one_to_one")
            if r.D_hat.isna().any():
                raise RuntimeError(f"{model} seed {seed}: {int(r.D_hat.isna().sum())} test pairs not replayed")
            out.append(r.assign(model=model, seed=seed))
            print(f"pair mode ({leader}): {name(model)} seed {seed}", flush=True)
    return pd.concat(out, ignore_index=True)


def stored_predictions(model: str, test: pd.DataFrame) -> dict:
    """{seed or "mean": frame (event_id, pair_id, D_hat[, non_positive_gap])} of a stored pair-mode replay."""
    seeds = list(MODELS[model][2])
    if ARITHMETIC[model] == "abs32":
        stage = MODELS[model][1].split("/")[2]
        files = {s: f"seed{s}" for s in seeds} | {"mean": "ensemble"}
        return {s: pd.read_csv(resolve(f"Extensions/Results/{stage}/predictions/{model}_{w}.csv"))
                for s, w in files.items()}
    d = pd.read_csv(resolve("Results/baselines_scores/dhat_v4_simulated_start_check.csv"))
    cols = ({0: "B5reg_simulated_start"} if model == "B5reg" else
            {s: f"main_s{s}_simulated_start" for s in seeds} | {"mean": "main_mean_simulated_start"})
    return {s: d[KEY + [c]].rename(columns={c: "D_hat"}) for s, c in cols.items()}


def md(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def f3(x) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.3f}".replace("-", "−")


def ci(v, lo, hi) -> str:
    return f"{f3(v)} ({f3(lo)} to {f3(hi)})"


def write(path: str, text: str) -> None:
    resolve(path).write_text(text, encoding="utf-8", newline="\n")


def to_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(resolve(path), index=False, lineterminator="\n")


# ---------------------------------------------------------------- gate
def gate(groups, events, test) -> bool:
    resolve(OUT).mkdir(parents=True, exist_ok=True)
    pred = pair_predictions(GATE_MODELS + REGENERATED, groups, events, test)
    rows = []
    for model in GATE_MODELS:
        mine = pred[pred.model.eq(model)]
        for seed, stored in stored_predictions(model, test).items():
            got = (mine.groupby(KEY, as_index=False)[["D_hat"]].mean() if seed == "mean"
                   else mine[mine.seed.eq(seed)])
            cols = KEY + ["D_hat"] + (["non_positive_gap"] if "non_positive_gap" in got and seed != "mean"
                                      and "non_positive_gap" in stored else [])
            j = test[KEY].merge(got[cols], on=KEY, validate="one_to_one").merge(
                stored[[c for c in cols if c in stored]], on=KEY, validate="one_to_one", suffixes=("", "_stored"))
            if len(j) != 84:
                raise RuntimeError(f"{model} seed {seed}: {len(j)} of 84 pairs joined")
            d = float(np.abs(j.D_hat - j.D_hat_stored).max())
            flags = (int((j.non_positive_gap.astype(bool) != j.non_positive_gap_stored.astype(bool)).sum())
                     if "non_positive_gap_stored" in j else None)
            rows.append({"model": model, "arithmetic": ARITHMETIC[model], "seed": str(seed), "n_pairs": len(j),
                         "max_abs_diff_D_hat": d, "gap_flag_mismatches": flags,
                         "passed": bool(d <= TOL and not flags)})
    table = pd.DataFrame(rows)
    to_csv(table, f"{OUT}/gate.csv")
    ok = bool(table.passed.all())
    L = ["# Chain-mode replay: gate", "",
         "With every car following its recorded leader (speed and `x_lead` of the pair table), the chain code "
         f"must reproduce the stored pair-mode D̂ (simulated start) within {TOL:g} on all 84 test pairs "
         "(`Docs/chain_mode_plan.md`).", "", f"**Gate {'PASSED' if ok else 'FAILED'}.**", "",
         md(["Model", "Arithmetic", "Stored seed", "Pairs", "Largest D̂ difference",
             "Non-positive-gap flags that differ", "Passed"],
            [[name(r["model"]), r["arithmetic"], r["seed"], r["n_pairs"], f"{r['max_abs_diff_D_hat']:.2g}",
              "not stored" if r["gap_flag_mismatches"] is None or pd.isna(r["gap_flag_mismatches"])
              else int(r["gap_flag_mismatches"]), "yes" if r["passed"] else "no"] for r in rows]), ""]
    if ok:
        regen = pred[pred.model.isin(REGENERATED)]
        to_csv(regen[["model", "seed", *KEY, "D_hat", "non_positive_gap", "speed_rmse", "gap_rmse"]],
               f"{OUT}/pair_mode_regenerated.csv")
        L += ["## Regenerated by replay", "",
              "U-ft, IDM-type and IDM-veh have no stored prediction file. Their pair-mode D̂ from the same code "
              "are in `pair_mode_regenerated.csv`; their scores are checked against the stored values by "
              "`Results/submission/make_table.py`.", ""]
    write(f"{OUT}/gate.md", "\n".join(L))
    print(table.to_string(index=False))
    print("gate", "PASSED" if ok else "FAILED")
    return ok


# ---------------------------------------------------------------- chain run
def eval_settings() -> dict:
    c = tomllib.loads(resolve("Configs/eval.toml").read_text())
    return {"n_boot": int(c["n_boot"]), "ci": float(c["ci"]), "seed": int(c["seed"]),
            "strata": tuple(c["strata"])}


def event_scores(sim: np.ndarray, measured: np.ndarray, cars: pd.DataFrame, kw: dict) -> dict:
    """Spearman and MAE over events (arrays in sorted event_id order), registered event bootstrap."""
    rows, labels = event_structure(cars.reset_index(drop=True), kw["strata"])
    if len(rows) != len(sim):
        raise ValueError("one value per event needed")
    rng = np.random.default_rng(kw["seed"])
    sp, ma = [], []
    for _ in range(kw["n_boot"]):
        _, e = resample_rows(rows, labels, rng)
        sp.append(spearman(sim[e], measured[e]))
        ma.append(np.mean(np.abs(sim[e] - measured[e])))
    q = [(1 - kw["ci"]) / 2, 1 - (1 - kw["ci"]) / 2]
    s_lo, s_hi = np.nanquantile(sp, q)
    m_lo, m_hi = np.quantile(ma, q)
    return {"n_events": len(sim), "spearman": spearman(sim, measured), "spearman_lo": s_lo, "spearman_hi": s_hi,
            "mae": float(np.mean(np.abs(sim - measured))), "mae_lo": m_lo, "mae_hi": m_hi}


def p_table(cars: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """P_k per (event, position): depth / platoon-leader depth (lead_depth of the position-2 row)."""
    lead = meta[meta.position.eq(2)].set_index("event_id").lead_depth
    p = cars.assign(P=cars.depth.to_numpy() / lead.loc[cars.event_id].to_numpy())
    return p.pivot_table(index="event_id", columns="position", values="P").sort_index()


def plot_growth(growth: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, blue = "#191919", "#666666", "#257de0"
    models = [m for m in growth.model.unique() if m != "measured"]
    measured = growth[growth.model.eq("measured")].sort_values("position")
    lo = max(0.0, np.floor((min(growth.median_P.min(), 1.0) - 0.1) * 10) / 10)
    hi = max(growth.median_P.max(), 1.0) * 1.08
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for ax, model in zip(axes.flat, models):
        g = growth[growth.model.eq(model)].sort_values("position")
        ax.axhline(1.0, color="#c9c9c9", lw=1, zorder=0)
        ax.plot([1, *measured.position], [1, *measured.median_P], color=ink, lw=2, ls="--", marker="o",
                ms=6, label="measured")
        ax.plot([1, *g.position], [1, *g.median_P], color=blue, lw=2, marker="s", ms=6, label="simulated chain")
        ax.set_title(name(model), fontsize=11, color=ink, loc="left")
        ax.text(5.15, g.median_P.iloc[-1], f"{g.median_P.iloc[-1]:.2f}", va="center", fontsize=9, color=ink)
        ax.text(5.15, measured.median_P.iloc[-1], f"{measured.median_P.iloc[-1]:.2f}", va="center",
                fontsize=9, color=soft)
        ax.set_xticks([1, 2, 3, 4, 5], ["1\nleader", "2", "3", "4", "5"])
        ax.set_xlim(0.8, 5.65)
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", color="#ececec", lw=0.8)
        ax.tick_params(colors=soft, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c9c9c9")
    # label values at position 5 must not collide: nudge when the two are close
    for ax in axes.flat:
        texts = ax.texts
        if len(texts) == 2 and abs(texts[0].get_position()[1] - texts[1].get_position()[1]) < 0.06 * (hi - lo):
            up, down = sorted(texts, key=lambda t: t.get_position()[1], reverse=True)
            mid = (up.get_position()[1] + down.get_position()[1]) / 2
            up.set_position((5.15, mid + 0.03 * (hi - lo)))
            down.set_position((5.15, mid - 0.03 * (hi - lo)))
    for ax in axes[:, 0]:
        ax.set_ylabel("median P (dip depth / leader's)", fontsize=9, color=soft)
    for ax in axes[1, :]:
        ax.set_xlabel("platoon position", fontsize=9, color=soft)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, fontsize=10)
    fig.suptitle("Dip growth down the platoon, chain-mode replay (exploratory, post hoc)", x=0.01, ha="left",
                 fontsize=12, color=ink)
    fig.text(0.01, 0.005, f"Median over {int(measured.n_events.iloc[0])} test events from 4 runs; 5-seed models: "
             "mean over seeds first. Each follower follows the simulated car ahead.", fontsize=8, color=soft)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(groups, events, test) -> None:
    gate_file = resolve(f"{OUT}/gate.csv")
    if not gate_file.exists() or not pd.read_csv(gate_file).passed.all():
        raise SystemExit("run `python -m phantomjam.chain gate` first; it must pass")
    kw = eval_settings()
    batch, excluded = chain_batch(groups, test)
    meta = batch.meta
    ids = sorted(meta.event_id.unique())
    to_csv(pd.DataFrame(excluded, columns=["event_id", "reason"]), f"{OUT}/excluded.csv")

    cars = []
    for model in CHAIN_MODELS:
        for seed in MODELS[model][2]:
            cars.append(replay(model, seed, batch).assign(model=model, seed=seed))
            print(f"chain: {name(model)} seed {seed}", flush=True)
    cars = pd.concat(cars, ignore_index=True)
    to_csv(cars[["model", "seed", *KEY, "position", "D_hat", "depth", "non_positive_gap", "min_gap",
                 "still_falling", "speed_rmse", "gap_rmse"]], f"{OUT}/chain_cars.csv")

    pair = pair_predictions(CHAIN_MODELS, groups, events, test)

    lead = meta[meta.position.eq(2)].set_index("event_id").lead_depth
    measured = p_table(meta.assign(depth=meta.D * meta.lead_depth), meta)
    m5 = measured[5].to_numpy()

    growth = [{"model": "measured", "position": k, "median_P": float(measured[k].median()), "n_events": len(ids)}
              for k in POSITIONS]
    per_event = [measured.reset_index().assign(model="measured", mode="road")]
    scores, nonpos, removed = [], [], {}
    for model in CHAIN_MODELS:
        c = cars[cars.model.eq(model)]
        mean_p = sum(p_table(c[c.seed.eq(s)], meta) for s in MODELS[model][2]) / len(MODELS[model][2])
        pair_p = sum(p_table(pair[pair.model.eq(model) & pair.seed.eq(s) & pair.event_id.isin(ids)], meta)
                     for s in MODELS[model][2]) / len(MODELS[model][2])
        per_event += [mean_p.reset_index().assign(model=model, mode="chain"),
                      pair_p.reset_index().assign(model=model, mode="pair")]
        growth += [{"model": model, "position": k, "median_P": float(mean_p[k].median()), "n_events": len(ids)}
                   for k in POSITIONS]
        bad = sorted(c[c.non_positive_gap].event_id.unique())
        removed[model] = bad
        for s in MODELS[model][2]:
            cs = c[c.seed.eq(s)]
            nonpos.append({"model": model, "seed": s, "cars_of": len(cs),
                           "cars_gap_le_0": int(cs.non_positive_gap.sum()),
                           "by_position": " ".join(f"{k}:{int(cs[cs.position.eq(k)].non_positive_gap.sum())}"
                                                   for k in POSITIONS),
                           "events_with_any": int(cs[cs.non_positive_gap].event_id.nunique())})
        seed_sp = [spearman(p_table(c[c.seed.eq(s)], meta)[5].to_numpy(), m5) for s in MODELS[model][2]]
        keep = [e for e in ids if e not in bad]
        for mode, p, subset in (("chain", mean_p, "all events"),
                                ("chain", mean_p, "non-positive-gap events removed"),
                                ("pair", pair_p, "all events")):
            use = keep if subset != "all events" else ids
            sim, meas = p.loc[use, 5].to_numpy(), measured.loc[use, 5].to_numpy()
            r = {"model": model, "mode": mode, "events": subset, "n_removed": len(ids) - len(use)}
            if len(use) >= 3:
                r.update(event_scores(sim, meas, meta[meta.event_id.isin(use)], kw))
            r.update({"n_events": len(use), "measured_above_1": int((meas > 1).sum()),
                      "simulated_above_1": int((sim > 1).sum()),
                      "same_side_of_1": int(((meas > 1) == (sim > 1)).sum()),
                      "above_1_in_both": int(((meas > 1) & (sim > 1)).sum()),
                      "seed_spearman_min": min(seed_sp) if mode == "chain" and subset == "all events" else np.nan,
                      "seed_spearman_max": max(seed_sp) if mode == "chain" and subset == "all events" else np.nan})
            scores.append(r)
    growth, scores, nonpos = pd.DataFrame(growth), pd.DataFrame(scores), pd.DataFrame(nonpos)
    to_csv(growth, f"{OUT}/growth.csv")
    to_csv(scores, f"{OUT}/scores.csv")
    to_csv(nonpos, f"{OUT}/nonpositive.csv")
    pe = pd.concat(per_event, ignore_index=True)[["model", "mode", "event_id", *POSITIONS]]
    to_csv(pe.rename(columns={k: f"P_{k}" for k in POSITIONS}), f"{OUT}/event_P.csv")

    # recorded leader integrated by the same rule, pair mode
    integ = pair_predictions(CHAIN_MODELS, groups, events, test, leader="integrated")
    pb = pair_batch(groups, test)
    dist = max(float(np.max(np.abs((f.x_lead.to_numpy() - f.x_lead.iloc[0])
                                   - np.r_[0.0, np.cumsum(DT * f.v_lead.to_numpy()[1:])]))) for f in pb.series)
    rows = []
    for model in CHAIN_MODELS:
        a, b = pair[pair.model.eq(model)], integ[integ.model.eq(model)]
        j = a[["seed", *KEY, "D_hat"]].merge(b[["seed", *KEY, "D_hat"]], on=["seed", *KEY], suffixes=("", "_int"),
                                             validate="one_to_one")
        mean = test[KEY + ["D"]].merge(j.groupby(KEY, as_index=False)[["D_hat", "D_hat_int"]].mean(), on=KEY)
        y = mean.D.to_numpy()
        rows.append({"model": model,
                     "spearman_x_lead": spearman(mean.D_hat.to_numpy(), y),
                     "spearman_integrated": spearman(mean.D_hat_int.to_numpy(), y),
                     "mae_x_lead": float(np.mean(np.abs(mean.D_hat - y))),
                     "mae_integrated": float(np.mean(np.abs(mean.D_hat_int - y))),
                     "max_abs_change_D_hat_mean": float(np.abs(mean.D_hat_int - mean.D_hat).max()),
                     "max_abs_change_D_hat_any_seed": float(np.abs(j.D_hat_int - j.D_hat).max()),
                     "max_leader_distance_difference_m": dist})
    integ_t = pd.DataFrame(rows)
    to_csv(integ_t, f"{OUT}/integrated_leader.csv")

    # B5 and the main model again with the float32 arithmetic (plan, "Simulation")
    rows = []
    for model in ("B5reg", "main"):
        alt = pd.concat([replay(model, s, batch, arithmetic="abs32").assign(seed=s) for s in MODELS[model][2]],
                        ignore_index=True)
        own = cars[cars.model.eq(model)]
        j = own[["seed", *KEY, "D_hat"]].merge(alt[["seed", *KEY, "D_hat"]], on=["seed", *KEY],
                                               suffixes=("", "_f32"), validate="one_to_one")
        p_own = sum(p_table(own[own.seed.eq(s)], meta) for s in MODELS[model][2]) / len(MODELS[model][2])
        p_alt = sum(p_table(alt[alt.seed.eq(s)], meta) for s in MODELS[model][2]) / len(MODELS[model][2])
        rows.append({"model": model, "max_abs_change_chain_D_hat": float(np.abs(j.D_hat_f32 - j.D_hat).max()),
                     "max_abs_change_P5": float(np.abs(p_alt[5] - p_own[5]).max()),
                     "spearman_P5_own": spearman(p_own[5].to_numpy(), m5),
                     "spearman_P5_float32": spearman(p_alt[5].to_numpy(), m5)})
    f32 = pd.DataFrame(rows)
    to_csv(f32, f"{OUT}/float32_check.csv")

    plot_growth(growth, resolve(f"{OUT}/growth_curve.png"))
    write_summary(ids, excluded, growth, scores, nonpos, removed, integ_t, f32, meta, float(lead.median()), kw)


def write_summary(ids, excluded, growth, scores, nonpos, removed, integ, f32, meta, lead_median, kw) -> None:
    n = len(ids)
    runs = meta.run_id.astype(str).nunique()
    types = meta.drop_duplicates("event_id").controller_type.astype(str).value_counts().to_dict()
    L = ["# Benchmark 5: chain-mode replay (exploratory, post hoc)", "",
         "When each follower follows the **simulated** car ahead, does a dip grow down the platoon as it did on "
         "the road? Definitions: `Docs/chain_mode_plan.md`, committed before any result. No pass or fail; "
         "nothing trained or tuned.", "",
         f"**{n} events from {runs} runs** ({', '.join(f'{v} {k}' for k, v in sorted(types.items()))}), amended "
         "analysis (3) test set, which had already been seen. Excluded events: "
         f"{len(excluded)}{'' if excluded else ' (none)'}.", ""]
    if excluded:
        L += [md(["Event", "Reason"], [[e["event_id"], e["reason"]] for e in excluded]), ""]
    learned = [m for m in CHAIN_MODELS if MODELS[m][0] != "idm"]
    med = growth.set_index(["model", "position"]).median_P
    below = all(med[m, k] < med["measured", k] for m in learned for k in POSITIONS)
    chain = scores[scores["mode"].eq("chain") & scores.events.eq("all events")].set_index("model")
    pair = scores[scores["mode"].eq("pair")].set_index("model")

    def span(x):
        return f"{x.min():.2f} to {x.max():.2f}"

    L += ["## What came out", "",
          f"- On the road the median dip grows from {med['measured', 2]:.2f} times the leader's at position 2 to "
          f"{med['measured', 5]:.2f} at position 5. The five neural models also grow it, to "
          f"{span(pd.Series([med[m, 5] for m in learned]))} at position 5, and "
          f"{'every one of their medians is below the measured one at positions 2 to 5' if below else 'not all of their medians are below the measured ones'}.",
          f"- IDM-veh grows it far less: {med['IDM-veh', 2]:.2f} at position 2, {med['IDM-veh', 5]:.2f} at position 5.",
          f"- Over events, the Spearman of simulated against measured P_5 is {span(chain.loc[learned].spearman)} for "
          f"the neural models and {chain.loc['IDM-veh'].spearman:.2f} for IDM-veh. Their intervals overlap widely "
          "and no difference between models is tested here.",
          f"- Chaining costs accuracy: the neural models' MAE of P_5 is {span(chain.loc[learned].mae)} in chain mode "
          f"against {span(pair.loc[learned].mae)} in pair mode.", ""]
    L += ["P_k = dip depth of the car at position k ÷ the platoon leader's recorded dip depth "
          f"(median leader dip {lead_median:.1f} m/s). The gate (pair mode reproduces the stored D̂) is in "
          "`gate.md`.", "", "## 1. Growth curve: median P_k over events", "", "![Growth curves](growth_curve.png)", ""]
    order = ["measured", *CHAIN_MODELS]
    rows = [[name(m)] + [f3(growth[growth.model.eq(m) & growth.position.eq(k)].median_P.iloc[0]) for k in POSITIONS]
            for m in order]
    L += [md(["", "position 2", "position 3", "position 4", "position 5"], rows), "",
          "## 2. P_5 over events: simulated against measured", "",
          f"95% intervals from {kw['n_boot']} resamples of whole events (seed {kw['seed']}). The seed range is the "
          "Spearman of each single seed.", ""]

    def row(r, extra):
        return [name(r.model), int(r.n_events), ci(r.spearman, r.spearman_lo, r.spearman_hi),
                ci(r.mae, r.mae_lo, r.mae_hi)] + extra

    chain_all = scores[scores["mode"].eq("chain") & scores.events.eq("all events")]
    L += [md(["Model", "Events", "Spearman (95%)", "MAE (95%)", "Spearman, single seeds"],
             [row(r, ["one seed" if r.seed_spearman_min == r.seed_spearman_max
                      else f"{f3(r.seed_spearman_min)} to {f3(r.seed_spearman_max)}"])
              for r in chain_all.itertuples()]), "",
          "## 3. Events with P_5 > 1", "",
          md(["Model", "Events", "Measured > 1", "Simulated > 1", "Same side of 1", "> 1 in both"],
             [[name(r.model), int(r.n_events), int(r.measured_above_1), int(r.simulated_above_1),
               int(r.same_side_of_1), int(r.above_1_in_both)] for r in chain_all.itertuples()]), "",
          "## 4. Non-positive simulated gaps (gaps are not clipped)", "",
          md(["Model", "Seed", "Cars with gap ≤ 0", "By position", "Events with such a car"],
             [[name(r.model), r.seed, f"{r.cars_gap_le_0} of {r.cars_of}", r.by_position, r.events_with_any]
              for r in nonpos.itertuples()]), "",
          "Scores with every event removed in which any seed of that model has such a car (a 5-seed model has "
          "five chances to lose an event, a 1-seed model one; the sets of events differ between models):", ""]
    sub = scores[scores.events.eq("non-positive-gap events removed")]
    L += [md(["Model", "Events left", "Spearman (95%)", "MAE (95%)", "Measured > 1", "Simulated > 1",
              "Same side of 1"],
             [row(r, [int(r.measured_above_1), int(r.simulated_above_1), int(r.same_side_of_1)])
              for r in sub.itertuples()]), "",
          "Removed events: " + "; ".join(f"{name(m)}: {', '.join(v) if v else 'none'}" for m, v in removed.items())
          + ".", "",
          "## 5. Reference: P_5 in pair mode (every car follows its recorded leader)", ""]
    ref = scores[scores["mode"].eq("pair")]
    L += [md(["Model", "Events", "Spearman (95%)", "MAE (95%)", "Simulated > 1", "Same side of 1"],
             [row(r, [int(r.simulated_above_1), int(r.same_side_of_1)]) for r in ref.itertuples()]), "",
          "## 6. Pair mode with the recorded leader integrated by the chain's rule", "",
          "The recorded leader's distance as Δt × `v_lead` instead of `x_lead`; D̂ against D on the 84 test "
          f"pairs (5-seed models: mean D̂). Largest difference between the two leader distances over a replay: "
          f"{integ.max_leader_distance_difference_m.iloc[0]:.2f} m.", "",
          md(["Model", "Spearman, `x_lead`", "Spearman, integrated", "MAE, `x_lead`", "MAE, integrated",
              "Largest change in D̂ (seed mean)", "Largest change in D̂ (any seed)"],
             [[name(r.model), f"{r.spearman_x_lead:.4f}", f"{r.spearman_integrated:.4f}", f"{r.mae_x_lead:.4f}",
               f"{r.mae_integrated:.4f}", f"{r.max_abs_change_D_hat_mean:.4f}",
               f"{r.max_abs_change_D_hat_any_seed:.4f}"] for r in integ.itertuples()]), "",
          "## 7. Arithmetic check for B5 and the main model", "",
          "Their chain replay keeps the float64 speed and gap of their stored pair-mode replay. With the float32 "
          "arithmetic of the other models instead:", "",
          md(["Model", "Largest change in a chain D̂", "Largest change in P_5", "Spearman of P_5 (own)",
              "Spearman of P_5 (float32)"],
             [[name(r.model), f"{r.max_abs_change_chain_D_hat:.2g}", f"{r.max_abs_change_P5:.2g}",
               f"{r.spearman_P5_own:.4f}", f"{r.spearman_P5_float32:.4f}"] for r in f32.itertuples()]), "",
          "## Status of the models", "",
          "V-ft, cf-V-ft, U-roll and IDM-veh are post hoc (`Extensions/`). Registered B5 and the main model are "
          "used here in a way their registration does not cover. 21 events from 4 runs, and recurring vehicles: "
          "the intervals describe resampling these events, not new runs.", "",
          "One correction during the work: a first run advanced the recorded platoon leader (ahead of position 2) "
          "with `x_lead`, against the plan. It was found by comparing position 2 with the integrated-leader pair "
          "mode, fixed, and rerun before any result was reported. Between the two runs no median P_k moved by more "
          "than 0.008, no chain Spearman of a model's mean by more than 0.002, no chain MAE by more than 0.003, and "
          "no event count changed. Single seeds and cars moved more (a single-seed Spearman by up to 0.035, one "
          "car's D̂ by up to 0.16).", "",
          "Files: `chain_cars.csv` (every car, model and seed), `event_P.csv`, `growth.csv`, `scores.csv`, "
          "`nonpositive.csv`, `excluded.csv`, `integrated_leader.csv`, `float32_check.csv`.", ""]
    write(f"{OUT}/summary.md", "\n".join(L))
    print("saved", resolve(f"{OUT}/summary.md"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gate", "run"])
    a = ap.parse_args(argv)
    groups, events, test = load_data()
    if len(test) != 84:
        raise SystemExit(f"expected 84 test pairs, found {len(test)}")
    if a.step == "gate":
        raise SystemExit(0 if gate(groups, events, test) else 1)
    run(groups, events, test)


if __name__ == "__main__":
    main()
