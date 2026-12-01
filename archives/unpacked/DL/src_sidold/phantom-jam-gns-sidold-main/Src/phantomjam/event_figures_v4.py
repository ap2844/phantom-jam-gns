"""Plot v4 events (amended analysis (3)): the five W1 example pairs of v3 (their events), the three
human events of the v3 figures, and two random analysed events per new dataset (seed 0). Each car's v4
lowest point (dot) and, for openACC campaigns, its v3 lowest point (cross) are marked, with the end of
its search (bar), the leader's arrival t_arr', the cap and the next leader slowdown's fall start.

Usage:  python -m phantomjam.event_figures_v4 --all
Reads Data/processed/<campaign>/events_v4.parquet and event_list_v4.parquet; writes
Results/events_v4/<campaign>/figures/event_<event_id>.png. Choices: Configs/events_v4.toml [figures].
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.event_figures import BG, GRID, INK, MUTED
from phantomjam.event_figures_v2 import COLORS
from phantomjam.events import STATUS_ANALYSED, leader_series


def figure_ids(name: str, events: pd.DataFrame, prs: pd.DataFrame, fig: dict, external: bool) -> list:
    if name == "astazero":
        return list(dict.fromkeys([e for e, _ in fig["w1_pairs"]] + fig["human_events"]))
    if not external:
        return []
    an = events.loc[events["status"] == STATUS_ANALYSED, "event_id"]
    with_d = sorted(set(an) & set(prs.loc[prs["D"].notna(), "event_id"]))
    if not with_d:
        return []
    rng = np.random.default_rng(fig["seed"])
    return sorted(rng.choice(with_d, size=min(fig["n_per_external"], len(with_d)), replace=False).tolist())


def plot_event(eid: str, ev: pd.Series, prs: pd.DataFrame, pairs: pd.DataFrame, camp_cfg: dict,
               out, highlight: set) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, v1, lead_pos = leader_series(camp_cfg, ev["file"])
    end = max(ev["window_end"], ev["t_cap"])
    lo, hi = ev["window_start"] - 10.0, end + 10.0
    m = (t >= lo) & (t <= hi)
    dip = (t >= ev["t_fall"] - 1e-9) & (t <= ev["window_end"] + 1e-9)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(11.6, 4.8), dpi=200)
    ax.axvspan(ev["window_start"], ev["t_fall"], color="#26292e", zorder=0)
    ax.axvspan(ev["t_fall"], ev["t_cap"], color="#1f2a38", zorder=0)
    ax.axvline(ev["t_arr3"], color=MUTED, lw=1.2, ls="--", zorder=1)
    if np.isfinite(ev.get("t_next_fall", np.nan)) and ev["t_next_fall"] < hi:
        ax.axvline(ev["t_next_fall"], color="#d98c5f", lw=1.6, ls="-.", zorder=1)
    ax.plot(t[m], v1[m], color=COLORS[0], lw=3.0, label=f"Car {lead_pos} (leader)", zorder=10)
    k = int(np.flatnonzero(dip)[np.nanargmin(v1[dip])])
    ax.scatter([t[k]], [v1[k]], s=110, color=COLORS[0], edgecolor=BG, linewidth=1.5, zorder=30)
    run = pairs[(pairs["file"] == ev["file"]) & (pairs["t"] >= lo) & (pairs["t"] <= hi)]
    has_v3 = "D_v3" in prs.columns
    for p, g in run.groupby("position", observed=True):
        pr = prs[prs["position"] == p]
        if not len(pr):
            continue
        r = pr.iloc[0]
        col = COLORS[(int(p) - 1) % len(COLORS)]
        lab = f"Car {p}  D = {r['D']:.2f}" if np.isfinite(r["D"]) else f"Car {p}  no D"
        if has_v3:
            lab += f" (v3 {r['D_v3']:.2f})" if np.isfinite(r["D_v3"]) else " (v3 no D)"
        lw = 3.0 if int(p) in highlight else 2.0
        ax.plot(g["t"], g["v"], color=col, lw=lw, label=lab, zorder=10 - int(p) / 100)
        ax.scatter([r["t_foll_min"]], [r["foll_min"]], s=110, color=col, edgecolor=BG,
                   linewidth=1.5, zorder=30)
        if has_v3 and np.isfinite(r["foll_min_v3"]) and abs(r["foll_min_v3"] - r["foll_min"]) > 1e-9:
            gt, gv = g["t"].to_numpy(), g["v"].to_numpy()
            kk = np.flatnonzero((gt >= ev["t_fall"] - 1e-9) & (gt <= r["foll_search_end_v3"] + 1e-9))
            if kk.size:
                j = kk[np.argmin(gv[kk])]
                ax.scatter([gt[j]], [gv[j]], s=120, marker="x", color=col, linewidth=2.5, zorder=31)
        ke = np.flatnonzero(np.isclose(g["t"].to_numpy(), r["foll_search_end"]))
        if ke.size:
            ax.scatter([r["foll_search_end"]], [g["v"].to_numpy()[ke[0]]], s=70, marker="|",
                       color=col, linewidth=2.5, zorder=31)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Time in run (s)", color=MUTED)
    ax.set_ylabel("Speed (m/s)", color=MUTED)
    ctype = ",".join(sorted(prs["controller_type"].unique())) if len(prs) else ""
    ax.set_title(f"{eid}  ({ctype}, {ev['split']}, {ev['window_rule']})  amended (3)\n"
                 "blue: search span to the cap; dots: v4 lowest point" + ("; crosses: v3 lowest point"
                                                                         if has_v3 else "")
                 + "; bars: search end; dashed: t_arr'; orange: next slowdown", loc="left",
                 color=INK, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_facecolor(BG)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--config", default="Configs/events_v4.toml")
    args = ap.parse_args(argv)
    cfg4 = load_config(args.config)
    camps_o = load_config("Configs/campaigns.toml")["campaign"]
    camps_x = load_config("Configs/campaigns_external.toml")["campaign"]
    names = cfg4["datasets"]["openacc"] + cfg4["datasets"]["external"] if args.all else args.campaign
    w1 = {}
    for e, p in cfg4["figures"]["w1_pairs"]:
        w1.setdefault(e, set()).add(p)
    for name in names:
        external = name in camps_x
        c = camps_x[name] if external else camps_o[name]
        d = resolve(f"Data/processed/{name}")
        if not (d / "event_list_v4.parquet").exists():
            continue
        events = pd.read_parquet(d / "event_list_v4.parquet")
        prs = pd.read_parquet(d / "events_v4.parquet")
        ids = figure_ids(name, events, prs, cfg4["figures"], external) if len(prs) else []
        if not ids:
            continue
        pairs = pd.read_parquet(resolve(c["pairs"]))
        out = resolve(f"Results/events_v4/{name}/figures")
        out.mkdir(parents=True, exist_ok=True)
        for eid in ids:
            ev = events.set_index("event_id").loc[eid]
            plot_event(eid, ev, prs[prs["event_id"] == eid], pairs, c, out / f"event_{eid}.png",
                       w1.get(eid, set()))
        print(name, "->", ids)


if __name__ == "__main__":
    main()
