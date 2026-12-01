"""Plot randomly chosen analysed v2 events (amended analysis), marking each car's lowest point.

Usage:  python -m phantomjam.event_figures_v2 --campaign astazero   (or --all)
Reads Data/processed/<campaign>/events_v2.parquet and event_list_v2.parquet; writes
Results/events_v2/<campaign>/figures/event_<event_id>.png. Count and seed: Configs/events_v2.toml.
Each car's lowest point is its minimum speed in the dip window, the value its depth uses.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.event_figures import BG, GRID, INK, MUTED, pick
from phantomjam.events import leader_series

COLORS = ["#f0efec", "#3987e5", "#d95926", "#199e70", "#c98500", "#9b6bd6", "#d6609b",
          "#5bc0de", "#a3c94a", "#e07b7b", "#8c8cff"]


def plot_event(eid: str, ev: pd.Series, prs: pd.DataFrame, pairs: pd.DataFrame, camp_cfg: dict,
               out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, v1, lead_pos = leader_series(camp_cfg, ev["file"])
    lo, hi = ev["window_start"] - 10.0, ev["window_end"] + 10.0
    m = (t >= lo) & (t <= hi)
    dip = (t >= ev["t_fall"] - 1e-9) & (t <= ev["window_end"] + 1e-9)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(11.6, 4.6), dpi=200)
    ax.axvspan(ev["window_start"], ev["t_fall"], color="#26292e", zorder=0)
    ax.axvspan(ev["t_fall"], ev["window_end"], color="#1f2a38", zorder=0)
    ax.plot(t[m], v1[m], color=COLORS[0], lw=3.0, label=f"Car {lead_pos} (leader)", zorder=10)
    k = int(np.flatnonzero(dip)[np.nanargmin(v1[dip])])
    ax.scatter([t[k]], [v1[k]], s=110, color=COLORS[0], edgecolor=BG, linewidth=1.5, zorder=30)
    if np.isfinite(ev.get("t_arr", np.nan)):
        ax.axvline(ev["t_arr"], color=MUTED, lw=1.2, ls="--", zorder=1)
    run = pairs[(pairs["file"] == ev["file"]) & (pairs["t"] >= lo) & (pairs["t"] <= hi)]
    for p, g in run.groupby("position", observed=True):
        pr = prs[prs["position"] == p]
        if not len(pr):
            continue
        col = COLORS[(int(p) - 1) % len(COLORS)]
        lab = f"Car {p}"
        if np.isfinite(pr["D"].iloc[0]):
            lab += f"  D = {pr['D'].iloc[0]:.2f}"
        ax.plot(g["t"], g["v"], color=col, lw=2.0, label=lab, zorder=10 - int(p) / 100)
        ax.scatter([pr["t_foll_min"].iloc[0]], [pr["foll_min"].iloc[0]], s=110, color=col,
                   edgecolor=BG, linewidth=1.5, zorder=30)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Time in run (s)", color=MUTED)
    ax.set_ylabel("Speed (m/s)", color=MUTED)
    ctype = ",".join(sorted(prs["controller_type"].unique())) if len(prs) else ""
    ax.set_title(f"{eid}  ({ctype}, {ev['split']}, {ev['window_rule']})  amended analysis\n"
                 "grey: start-level window, blue: dip window, dots: each car's lowest point"
                 + (", dashed: leader reaches its low speed" if np.isfinite(ev.get("t_arr", np.nan))
                    else ""), loc="left", color=INK, fontsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_facecolor(BG)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK,
              fontsize=12 if len(prs) > 5 else 13)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every campaign with a v2 event list")
    ap.add_argument("--config", default="Configs/events_v2.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    cfg2, camps = load_config(args.config), load_config(args.campaigns)
    names = ([c for c in camps["campaign"]
              if resolve(f"Data/processed/{c}/event_list_v2.parquet").exists()]
             if args.all else args.campaign)
    for name in names:
        c = camps["campaign"][name]
        d = resolve(f"Data/processed/{name}")
        events = pd.read_parquet(d / "event_list_v2.parquet")
        if not len(events) or not (events["status"] == "analysed").any():
            print(name, "-> no analysed event, no figure")
            continue
        prs = pd.read_parquet(d / "events_v2.parquet")
        pairs = pd.read_parquet(resolve(c["pairs"]))
        out = resolve(f"Results/events_v2/{name}/figures")
        out.mkdir(parents=True, exist_ok=True)
        ids = pick(events, cfg2["figures"]["n_per_campaign"], cfg2["figures"]["seed"])
        for eid in ids:
            ev = events.set_index("event_id").loc[eid]
            plot_event(eid, ev, prs[prs["event_id"] == eid], pairs, c, out / f"event_{eid}.png")
        print(name, "->", ids)


if __name__ == "__main__":
    main()
