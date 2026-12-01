"""Plot randomly chosen analysed events (Configs/events.toml [figures]: count and seed).

Usage:  python -m phantomjam.event_figures --campaign astazero
Reads Data/processed/<campaign>/events.parquet and event_list.parquet; writes
Results/events/<campaign>/figures/event_<event_id>.png. Dark style, matching Docs/viva.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from phantomjam.config import load_config, resolve
from phantomjam.events import STATUS_ANALYSED, leader_series

COLORS = ["#f0efec", "#3987e5", "#d95926", "#199e70", "#c98500", "#9b6bd6", "#d6609b"]
BG, INK, MUTED, GRID = "#16191d", "#f0efec", "#c3c2b7", "#2e3238"


def pick(events: pd.DataFrame, n: int, seed: int) -> list[str]:
    ids = sorted(events.loc[events["status"] == STATUS_ANALYSED, "event_id"])
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


def plot_event(eid: str, ev: pd.Series, prs: pd.DataFrame, pairs: pd.DataFrame, camp_cfg: dict,
               out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, v1, lead_pos = leader_series(camp_cfg, ev["file"])
    lo, hi = ev["window_start"] - 10.0, ev["window_end"] + 10.0
    m = (t >= lo) & (t <= hi)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(11.6, 4.6), dpi=200)
    ax.axvspan(ev["window_start"], ev["t_fall"], color="#26292e", zorder=0)
    ax.axvspan(ev["t_fall"], ev["window_end"], color="#1f2a38", zorder=0)
    ax.plot(t[m], v1[m], color=COLORS[0], lw=3.0, label=f"Car {lead_pos} (leader)", zorder=10)
    run = pairs[(pairs["file"] == ev["file"]) & (pairs["t"] >= lo) & (pairs["t"] <= hi)]
    for p, g in run.groupby("position", observed=True):
        pr = prs[prs["position"] == p]
        lab = f"Car {p}"
        if len(pr) and np.isfinite(pr["D"].iloc[0]):
            lab += f"  D = {pr['D'].iloc[0]:.2f}"
        ax.plot(g["t"], g["v"], color=COLORS[(int(p) - 1) % len(COLORS)], lw=2.0, label=lab,
                zorder=10 - int(p))
        if len(pr):
            ax.scatter([pr["t_foll_min"].iloc[0]], [pr["foll_min"].iloc[0]], s=30,
                       color=COLORS[(int(p) - 1) % len(COLORS)], zorder=20)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Time in run (s)", color=MUTED)
    ax.set_ylabel("Speed (m/s)", color=MUTED)
    ctype = prs["controller_type"].iloc[0] if len(prs) else ""
    ax.set_title(f"{eid}  ({ctype}, {ev['split']})   grey: start-level window, blue: dip window",
                 loc="left", color=INK, fontsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_facecolor(BG)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK,
              fontsize=13)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--config", default="Configs/events.toml")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    ecfg, camps = load_config(args.config), load_config(args.campaigns)
    for name in args.campaign:
        c = camps["campaign"][name]
        d = resolve(f"Data/processed/{name}")
        events = pd.read_parquet(d / "event_list.parquet")
        prs = pd.read_parquet(d / "events.parquet")
        pairs = pd.read_parquet(resolve(c["pairs"]))
        out = resolve(f"Results/events/{name}/figures")
        out.mkdir(parents=True, exist_ok=True)
        ids = pick(events, ecfg["figures"]["n_per_campaign"], ecfg["figures"]["seed"])
        for eid in ids:
            ev = events.set_index("event_id").loc[eid]
            plot_event(eid, ev, prs[prs["event_id"] == eid], pairs, c, out / f"event_{eid}.png")
        print(name, "->", ids)


if __name__ == "__main__":
    main()
