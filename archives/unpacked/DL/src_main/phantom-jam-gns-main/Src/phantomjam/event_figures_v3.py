"""Plot v3 events (amended analysis (2)): the same events as the v2 figures, plus three AstaZero
human events not among them (seed 0). Each car's v3 lowest point and the end of its search are
marked; the v2 window end and the cap are drawn.

Usage:  python -m phantomjam.event_figures_v3 --all     (or --campaign astazero)
Reads Data/processed/<campaign>/events_v3.parquet and event_list_v3.parquet; writes
Results/events_v3/<campaign>/figures/event_<event_id>.png. Count and seed: Configs/events_v3.toml.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.event_figures import BG, GRID, INK, MUTED, pick
from phantomjam.event_figures_v2 import COLORS
from phantomjam.events import STATUS_ANALYSED, leader_series


def figure_ids(name: str, events: pd.DataFrame, prs: pd.DataFrame, fig: dict) -> list[str]:
    """The v2 figure events (pick() on the same event list and seed), plus `extra_human` AstaZero
    human events not among them, drawn at random with the same seed."""
    ids = pick(events, fig["n_per_campaign"], fig["seed"])
    if name == "astazero" and fig.get("extra_human", 0):
        an = set(events.loc[events["status"] == STATUS_ANALYSED, "event_id"])
        human = sorted(set(prs.loc[prs["controller_type"] == "human", "event_id"]) & an - set(ids))
        rng = np.random.default_rng(fig["seed"])
        ids += sorted(rng.choice(human, size=min(fig["extra_human"], len(human)),
                                 replace=False).tolist())
    return ids


def plot_event(eid: str, ev: pd.Series, prs: pd.DataFrame, pairs: pd.DataFrame, camp_cfg: dict,
               out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, v1, lead_pos = leader_series(camp_cfg, ev["file"])
    lo, hi = ev["window_start"] - 10.0, max(ev["window_end"], ev["t_cap"]) + 10.0
    m = (t >= lo) & (t <= hi)
    dip = (t >= ev["t_fall"] - 1e-9) & (t <= ev["window_end"] + 1e-9)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(11.6, 4.6), dpi=200)
    ax.axvspan(ev["window_start"], ev["t_fall"], color="#26292e", zorder=0)
    ax.axvspan(ev["t_fall"], ev["t_cap"], color="#1f2a38", zorder=0)
    ax.axvline(ev["window_end"], color=MUTED, lw=1.2, ls=":", zorder=1)
    ax.axvline(ev["t_arr3"], color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.plot(t[m], v1[m], color=COLORS[0], lw=3.0, label=f"Car {lead_pos} (leader)", zorder=10)
    k = int(np.flatnonzero(dip)[np.nanargmin(v1[dip])])
    ax.scatter([t[k]], [v1[k]], s=110, color=COLORS[0], edgecolor=BG, linewidth=1.5, zorder=30)
    run = pairs[(pairs["file"] == ev["file"]) & (pairs["t"] >= lo) & (pairs["t"] <= hi)]
    for p, g in run.groupby("position", observed=True):
        pr = prs[prs["position"] == p]
        if not len(pr):
            continue
        r = pr.iloc[0]
        col = COLORS[(int(p) - 1) % len(COLORS)]
        lab = f"Car {p}  D = {r['D']:.2f}" if np.isfinite(r["D"]) else f"Car {p}  no D"
        if np.isfinite(r["D_v2"]):
            lab += f" (v2 {r['D_v2']:.2f})"
        ax.plot(g["t"], g["v"], color=col, lw=2.0, label=lab, zorder=10 - int(p) / 100)
        ax.scatter([r["t_foll_min"]], [r["foll_min"]], s=110, color=col, edgecolor=BG,
                   linewidth=1.5, zorder=30)
        ke = np.flatnonzero(np.isclose(g["t"].to_numpy(), r["foll_search_end"]))
        if ke.size:
            ax.scatter([r["foll_search_end"]], [g["v"].to_numpy()[ke[0]]], s=70, marker="|",
                       color=col, linewidth=2.5, zorder=31)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Time in run (s)", color=MUTED)
    ax.set_ylabel("Speed (m/s)", color=MUTED)
    ctype = ",".join(sorted(prs["controller_type"].unique())) if len(prs) else ""
    ax.set_title(f"{eid}  ({ctype}, {ev['split']}, {ev['window_rule']})  amended (2)\n"
                 "blue: search span to the cap; dots: each car's v3 lowest point; bars: search end; "
                 "dashed: leader arrival t_arr'; dotted: v2 window end", loc="left", color=INK,
                 fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_facecolor(BG)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK,
              fontsize=11 if len(prs) > 5 else 12)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every campaign with a v3 event list")
    ap.add_argument("--config", default="Configs/events_v3.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    cfg3, camps = load_config(args.config), load_config(args.campaigns)
    names = ([c for c in camps["campaign"]
              if resolve(f"Data/processed/{c}/event_list_v3.parquet").exists()]
             if args.all else args.campaign)
    for name in names:
        c = camps["campaign"][name]
        d = resolve(f"Data/processed/{name}")
        events = pd.read_parquet(d / "event_list_v3.parquet")
        if not len(events) or not (events["status"] == STATUS_ANALYSED).any():
            print(name, "-> no analysed event, no figure")
            continue
        prs = pd.read_parquet(d / "events_v3.parquet")
        pairs = pd.read_parquet(resolve(c["pairs"]))
        out = resolve(f"Results/events_v3/{name}/figures")
        out.mkdir(parents=True, exist_ok=True)
        ids = figure_ids(name, events, prs, cfg3["figures"])
        for eid in ids:
            ev = events.set_index("event_id").loc[eid]
            plot_event(eid, ev, prs[prs["event_id"] == eid], pairs, c, out / f"event_{eid}.png")
        print(name, "->", ids)


if __name__ == "__main__":
    main()
