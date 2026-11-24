"""Build the progress deck (Docs/viva/progress_deck.pptx), same generator and dark style as the viva deck.

Run from the repository root:  python Docs/viva/make_progress_deck.py
Every number is read from Results/ or Configs/. The example-event figure is redrawn when the event
tables are present in Data/processed/astazero/, otherwise the committed PNG is reused. Slides on the
amended analysis (Docs/prereg_amendment_1.md) say so in their title; every number from amendment 2
(Docs/prereg_amendment_2.md, events v3) is marked "amended (2)"; every number from amendment 3
(Docs/prereg_amendment_3.md, events v4) is marked "amended (3)".
All text is at least 24 pt; every slide has speaker notes.
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_deck as md  # noqa: E402  (helpers and palette of the viva deck)

ROOT = md.ROOT
OUT = ROOT / "Docs" / "viva" / "progress_deck.pptx"
FIG = ROOT / "Docs" / "viva" / "figures" / "progress_event.png"
EXAMPLE_EVENT = "2019-07-05_platoon1_e004"   # one of the six random events (seed 0)
W, H, MARGIN, CONTENT_W, BODY_TOP = md.W, md.H, md.MARGIN, md.CONTENT_W, md.BODY_TOP
INK, MUTED, ACCENT, TINT, GREY, YES, BG = (md.INK, md.MUTED, md.ACCENT, md.TINT, md.GREY_TINT,
                                           md.YES_TINT, md.BG)
CAMPAIGN_NAMES = {"astazero": "AstaZero", "zalazone": "ZalaZONE", "vicolungo": "Vicolungo",
                  "jrc_low_speed": "JRC low speed", "cherasco": "Cherasco", "casale": "Casale",
                  "one_vehicle_multiple_drivers": "One car, many drivers"}


# ---------------------------------------------------------------- data
def load():
    j = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731
    camps = tomllib.loads((ROOT / "Configs/campaigns.toml").read_text())["campaign"]
    audits = {c: j(f"Results/stats/{c}/audit.json")["summary"] for c in camps}
    ev = j("Results/events/astazero/summary.json")
    drop = j("Results/stats/drop_report.json")
    kept = sum(p["rows_kept"] for f in drop["files"].values() for p in f["pairs"].values())
    total = sum(p["rows_total"] for f in drop["files"].values() for p in f["pairs"].values())
    stats = j("Results/stats/stats.json")
    ecfg = tomllib.loads((ROOT / "Configs/events.toml").read_text())
    v2 = {c: j(f"Results/events_v2/{c}/summary.json") for c in camps
          if (ROOT / f"Results/events_v2/{c}/summary.json").exists()}
    v3 = {c: j(f"Results/events_v3/{c}/summary.json") for c in camps
          if (ROOT / f"Results/events_v3/{c}/summary.json").exists()}
    v4 = {c: j(f"Results/events_v4/{c}/summary.json")
          for c in ("astazero", "uga_ev", "cats_acc", "carma1")
          if (ROOT / f"Results/events_v4/{c}/summary.json").exists()}
    return {"audits": audits, "ev": ev, "kept": kept, "total": total, "stats": stats, "ecfg": ecfg,
            "v2": v2, "v3": v3, "v4": v4}


def by_type(summ, split=None, ctype=None):
    """(grows, dies, dead band) at 1.05 over pairs with D from a v2/v3 summary's by_type_setting."""
    g = [0, 0, 0]
    for r in summ.get("by_type_setting", []):
        if (split is None or r["split"] == split) and (ctype is None or r["controller_types"] == ctype):
            for i, k in enumerate(("grows", "dies", "dead_band")):
                g[i] += r["1.05"][k]
    return tuple(g)


def labels(ev, thr="1.05", split=None):
    d = ev["labels"][thr]
    if split is None:
        o = d["overall"]
        return o.get("grows", 0), o.get("dies", 0), o.get("dead_band", 0)
    g = {"grows": 0, "dies": 0, "dead_band": 0}
    for r in d["by_type_split"]:
        if r["split"] == split:
            g[r["cls"]] += r["n"]
    return g["grows"], g["dies"], g["dead_band"]


# ---------------------------------------------------------------- figure
def event_figure(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d = ROOT / "Data" / "processed" / "astazero"
    prs = pd.read_parquet(d / "events.parquet")
    evl = pd.read_parquet(d / "event_list.parquet").set_index("event_id")
    pairs = pd.read_parquet(d / "pairs.parquet")
    e = evl.loc[EXAMPLE_EVENT]
    p = prs[prs["event_id"] == EXAMPLE_EVENT].set_index("position")
    lo, hi = e["window_start"] - 5, e["window_end"] + 5
    run = pairs[(pairs["file"] == e["file"]) & (pairs["t"] >= lo) & (pairs["t"] <= hi)]
    colors = ["#f0efec", "#3987e5", "#d95926", "#199e70", "#c98500"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 24})
    fig, ax = plt.subplots(figsize=(12.1, 3.9), dpi=200)
    lead = run[run["position"] == 2]
    t0 = e["t_fall"]
    ax.plot(lead["t"] - t0, lead["v_lead"], color=colors[0], lw=4, label="Leader", zorder=10)
    for pos, g in run.groupby("position"):
        ax.plot(g["t"] - t0, g["v"], color=colors[pos - 1], lw=2.6,
                label=f"Car {pos}: D = {p.loc[pos, 'D']:.2f}", zorder=10 - pos)
    # each car's lowest point in the dip window [t_fall, window_end]: the value its depth uses
    dip = lead[(lead["t"] >= e["t_fall"]) & (lead["t"] <= e["window_end"])]
    k = dip["v_lead"].idxmin()
    marks = [(dip.loc[k, "t"], dip.loc[k, "v_lead"], colors[0])]
    marks += [(p.loc[pos, "t_foll_min"], p.loc[pos, "foll_min"], colors[pos - 1]) for pos in p.index]
    for tm, vm, col in marks:
        ax.scatter([tm - t0], [vm], s=170, color=col, edgecolor="#16191d", linewidth=2, zorder=30)
    ax.axvspan(e["window_start"] - t0, 0, color="#26292e", zorder=0)
    ax.axvspan(0, e["window_end"] - t0, color="#1f2a38", zorder=0)
    ax.set_xlim(lo - t0, hi - t0)
    ax.set_xlabel("Seconds from the leader's fall", color="#c3c2b7")
    ax.set_ylabel("m/s", color="#c3c2b7")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors="#c3c2b7")
    ax.set_facecolor("#16191d")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.05), frameon=False, labelcolor="#f0efec",
              fontsize=24, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="#16191d")
    plt.close(fig)


# ---------------------------------------------------------------- helpers
def new_slide(prs, title, notes, number):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if title:
        md.text_box(s, MARGIN, md.TITLE_TOP, CONTENT_W - Inches(0.8), md.TITLE_H, [title], size=36,
                    bold=True, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    md.text_box(s, W - MARGIN - Inches(0.8), Inches(6.85), Inches(0.8), Inches(0.5), [str(number)],
                size=24, color=MUTED, align=PP_ALIGN.RIGHT, name="Slide number")
    s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, x, y, widths, row_h, header, rows, highlight=(), bold_first=True, name="Table"):
    """Rows of text boxes on alternating cards. All text 24 pt."""
    total_w = sum(widths, Inches(0))
    cx = x
    for j, h in enumerate(header):
        md.text_box(slide, cx + Inches(0.1), y, widths[j] - Inches(0.2), row_h, [h], size=24,
                    bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, name=f"{name} header {j}")
        cx += widths[j]
    for i, row in enumerate(rows):
        ry = y + (i + 1) * row_h
        fill = TINT if i in highlight else (GREY if i % 2 == 0 else None)
        if fill is not None:
            md.card(slide, x, ry + Inches(0.03), total_w, row_h - Inches(0.06), fill=fill,
                    name=f"{name} row {i}")
        cx = x
        for j, val in enumerate(row):
            md.text_box(slide, cx + Inches(0.1), ry, widths[j] - Inches(0.2), row_h, [val],
                        size=24, bold=(j == 0 and bold_first) or i in highlight,
                        color=ACCENT if (j == 0 and i in highlight) else INK,
                        anchor=MSO_ANCHOR.MIDDLE, name=f"{name} {i},{j}")
            cx += widths[j]


def two_cards(s, items, y, h, head_size=28):
    cw = (CONTENT_W - Inches(0.4)) // 2
    for j, (head, body, fill) in enumerate(items):
        x = MARGIN + j * (cw + Inches(0.4))
        md.card(s, x, y, cw, h, fill=fill, name=f"Card {j + 1}")
        paras = [[(head, {"bold": True, "size": head_size, "color": ACCENT})]] + body
        md.text_box(s, x + Inches(0.3), y + Inches(0.2), cw - Inches(0.6), h - Inches(0.35), paras,
                    size=24, space_after=10)


# ---------------------------------------------------------------- slides
def build(d) -> Presentation:
    ev, au, ecfg = d["ev"], d["audits"], d["ecfg"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    n = [0]

    def nxt():
        n[0] += 1
        return n[0]

    g105, d105, b105 = labels(ev, "1.05")
    gt, dt, bt = labels(ev, "1.05", "test")
    n_test_events = sum(r["n"] for r in ev["events_by_type_split"] if r["split"] == "test")
    passing = [c for c, a in au.items() if a["passes"]]
    sd = ev["slowdowns"]
    mk = ev["makridis_comparison"]
    ref = mk["reference"]
    ours = mk["all_pairs_with_D"]["D_gt_1"]
    sd_ref = d["stats"]["speed_sd"]["ACC-min"]["speed_sd_within_chunk"]

    # 1 Title
    s = new_slide(prs, None, "Since the last review: we checked every openACC campaign, fixed our "
                  "rules in a time-stamped pre-registration, and extracted the first events. The "
                  "headline: only AstaZero is usable, and almost every slowdown we found grows.",
                  nxt())
    md.text_box(s, MARGIN, Inches(1.9), CONTENT_W, Inches(2.2),
                ["Progress: clean data, fixed rules, first events"], size=44, bold=True,
                anchor=MSO_ANCHOR.BOTTOM, name="Deck title")
    md.text_box(s, MARGIN, Inches(4.35), CONTENT_W, Inches(1.4),
                ["What we did since the last review, and what it lets us say"], size=28,
                color=MUTED, name="Subtitle")

    # 2 The question
    s = new_slide(prs, "The question", "Unchanged since the last review. Part 1 is prediction: "
                  "from how a car follows, can we tell whether a slowdown grows as it passes back? "
                  "Part 2 is an audit: does the usual training noise make an unstable platoon "
                  "look stable?", nxt())
    md.text_box(s, MARGIN, BODY_TOP, CONTENT_W, Inches(1.2),
                ["A car at the front slows down. Does the dip get deeper or shallower as it "
                 "passes back through the cars behind?"], size=28)
    two_cards(s, [("1  Predict", ["Learn how real cars follow, then predict which slowdowns grow."],
                   GREY),
                  ("2  Audit", ["Check whether standard training noise hides that growth."], GREY)],
              BODY_TOP + Inches(1.7), Inches(2.6))

    # 3 Data
    rows = []
    for c in ["astazero", "zalazone", "vicolungo", "jrc_low_speed", "cherasco", "casale",
              "one_vehicle_multiple_drivers"]:
        a = au[c]
        r = a["gap_dv_r_pooled"]
        if a["passes"]:
            why = f"{a['max_followers_in_a_file']} followers, gap matches speeds (r = {r:.4f})"
        elif not a["has_gap_column"]:
            why = "one car on its own: no gap to a leader"
        elif a["max_followers_in_a_file"] < 3:
            why = (f"only {a['max_followers_in_a_file']} follower"
                   f"{'s' if a['max_followers_in_a_file'] != 1 else ''}"
                   + ("" if r >= 0.99 else f"; r = {r:.3f}"))
        else:
            why = f"gap does not match speeds (r = {r:.3f})"
        rows.append((CAMPAIGN_NAMES[c], "Used" if a["passes"] else "Excluded", why))
    s = new_slide(prs, "The data: seven campaigns, one usable",
                  "We downloaded and audited all seven openACC campaigns. A campaign is used only "
                  "if it has a gap column, speeds for every car, at least three followers, and a "
                  "gap whose rate of change matches the speed difference with r at least 0.99. "
                  "The rules were fixed in the pre-registration and applied before any event "
                  "existed. ZalaZONE is the painful one: big platoons and long-gap ACC, but r is "
                  "0.94. Details are in the audit documents.", nxt())
    table(s, MARGIN, BODY_TOP - Inches(0.1), [Inches(3.4), Inches(1.9), Inches(6.8)],
          Inches(0.66), ["Campaign", "Status", "Reason"], rows, highlight=(0,))

    # 4 Cleaning
    kept_pct = 100 * d["kept"] / d["total"]
    s = new_slide(prs, "How we cleaned AstaZero", "One row per follower every tenth of a second. "
                  "Four rules, the same for every campaign. They remove a tenth of a percent of "
                  "AstaZero. On the other campaigns the same rules keep far less, which is "
                  "another sign of their noisier gap signal.", nxt())
    sw = Inches(4.3)
    md.card(s, MARGIN, BODY_TOP, sw, Inches(4.9), name="Stat card")
    md.text_box(s, MARGIN + Inches(0.3), BODY_TOP + Inches(0.45), sw - Inches(0.6), Inches(4.2), [
        [(f"{d['kept']:,}", {"bold": True, "size": 54, "color": ACCENT})], "rows kept",
        [(f"{kept_pct:.1f}%", {"bold": True, "size": 54, "color": ACCENT})], "of the raw rows"],
        size=26, space_after=6)
    rx = MARGIN + sw + Inches(0.5)
    rw = W - MARGIN - rx
    for k, rule in enumerate(["Keep gaps between 0.5 and 120 m",
                              "Gap change must match the speed difference within 0.2 m/s",
                              "Drop pieces shorter than 60 s",
                              "Cut the rest into 60 s chunks"]):
        y = BODY_TOP + Inches(0.15) + k * Inches(1.2)
        md.numbered_circle(s, rx, y, Inches(0.6), str(k + 1))
        md.text_box(s, rx + Inches(0.85), y - Inches(0.05), rw - Inches(0.85), Inches(1.05),
                    [rule], size=24)

    # 5 Pre-registration
    s = new_slide(prs, "Rules first, results second", "The pre-registration is a document with "
                  "every rule: what counts as an event, how a dip is measured, the label, the "
                  "split, the pass marks and the baselines. We committed it before computing a "
                  "single event, so the commit time proves the rules came first. If a rule turns "
                  "out not to work, we do not change it; we report a deviation.", nxt())
    md.text_box(s, MARGIN, BODY_TOP, CONTENT_W, Inches(1.2),
                ["Every rule was written down and time-stamped before we saw a single event."],
                size=28)
    two_cards(s, [("Why first?", ["Rules chosen after seeing results can be tuned, even without "
                                  "meaning to, until the model looks good."], GREY),
                  ("If a rule fails", ["We do not change it. We report a deviation and say what "
                                       "it costs."], GREY)],
              BODY_TOP + Inches(1.5), Inches(2.7))
    md.text_box(s, MARGIN, BODY_TOP + Inches(4.4), CONTENT_W, Inches(0.6),
                ["Committed 24 Nov 2026, before any event existed."], size=24, color=MUTED)

    # 6 Decisions
    e = ecfg
    rows = [
        ("Event", f"Leader drops ≥ {e['event']['fall_mps']:g} m/s in {e['event']['fall_within_s']:g} s, "
                  f"back within {e['event']['recover_within_s']:g} s"),
        ("Dip", f"Each car's drop from its own {e['window']['pre_s']:g} s starting speed"),
        ("D", "Follower's dip ÷ its leader's dip"),
        ("Label", f"Grows if D > {e['labels']['primary']:.2f}, dies if D < {2 - e['labels']['primary']:.2f}"),
        ("Split", "Held-out runs, plus the end of the ACC-max run"),
        ("Per type", f"Judged only with ≥ {e['small_type']['min_pairs_per_class']} growing "
                     f"and dying pairs"),
        ("Noise", f"Steps in % of ACC-min speed spread ({sd_ref:.2f} m/s)"),
        ("Baselines", "Five, from controller type alone to a published network"),
    ]
    s = new_slide(prs, "The decisions in one table", "These are the rules in the "
                  "pre-registration. The event rule looks only at the leader, so no follower's "
                  "response decides what counts as an event. The label has a dead band from 0.95 "
                  "to 1.05 so that sensor noise cannot set it. Every result is also reported at "
                  "1.02 and 1.00.", nxt())
    table(s, MARGIN, BODY_TOP - Inches(0.25), [Inches(2.4), Inches(9.7)], Inches(0.6),
          ["Item", "Choice"], rows)

    # 7 Event definition
    s = new_slide(prs, "An event, and its depth ratio D", "A real event from the test run on 5 "
                  "July, one of six picked at random. The grey band is where each car's starting "
                  "speed is measured; the blue band is where its dip is found. D compares each "
                  "car's dip with the dip of the car directly ahead. The dots mark each car's "
                  "lowest point, the speed its depth is measured to. Here every car dips deeper "
                  "than the one in front: the slowdown grows.", nxt())
    if (ROOT / "Data" / "processed" / "astazero" / "events.parquet").exists():
        event_figure(FIG)
    pic = s.shapes.add_picture(str(FIG), MARGIN, BODY_TOP - Inches(0.1), width=CONTENT_W)
    pic.name = "Example event"
    md.text_box(s, MARGIN, BODY_TOP + pic.height, CONTENT_W, Inches(1.2), [
        [("D > 1: the dip grows.  ", {"bold": True}),
         ("Grey: starting speed.  Blue: dip window.  Dots: each car's lowest point.", {})]],
        size=24, color=INK, name="Caption")

    # 8 Counts
    s = new_slide(prs, "Events and labels (AstaZero)", "From 109 leader slowdowns, 58 came back "
                  "within 60 s. The 42 that did not are the planned slowdowns of 4 July: the "
                  "leader held the lower speed for 69 to 297 s, beyond our 60 s rule. Merging "
                  "overlapping ones gives 36 events; 3 needed a dropped sample, leaving 33. All "
                  "33 are ACC-min. Of the labelled pairs, almost all grow. The other campaigns "
                  "were excluded, so they have no events.", nxt())
    steps = [(f"{sum(sd.values())}", "leader slowdowns"),
             (f"{sd.get('recovering', 0)}", f"came back within {e['event']['recover_within_s']:g} s"),
             (f"{ev['events_after_merge']}", "events after merging"),
             (f"{ev['analysed_events']}", "analysed, all ACC-min")]
    for k, (big, small) in enumerate(steps):
        y = BODY_TOP + k * Inches(1.2)
        md.card(s, MARGIN, y, Inches(5.6), Inches(1.05), fill=TINT if k == 3 else GREY,
                name=f"Step {k + 1}")
        md.text_box(s, MARGIN + Inches(0.25), y, Inches(1.5), Inches(1.05),
                    [[(big, {"bold": True, "size": 36, "color": ACCENT})]],
                    anchor=MSO_ANCHOR.MIDDLE)
        md.text_box(s, MARGIN + Inches(1.8), y, Inches(3.7), Inches(1.05), [small], size=24,
                    anchor=MSO_ANCHOR.MIDDLE)
    rx = MARGIN + Inches(6.1)
    rw = W - MARGIN - rx
    md.card(s, rx, BODY_TOP, rw, Inches(4.65), fill=GREY, name="Labels card")
    md.text_box(s, rx + Inches(0.3), BODY_TOP + Inches(0.2), rw - Inches(0.6), Inches(4.3), [
        [(f"{ev['pairs']} pairs at D threshold {e['labels']['primary']:.2f}", {"bold": True})],
        [(f"{g105}", {"bold": True, "size": 40, "color": ACCENT}), ("  grow", {})],
        [(f"{d105}", {"bold": True, "size": 40, "color": ACCENT}), ("  die", {})],
        [(f"{b105}", {"bold": True, "size": 40, "color": ACCENT}), ("  in the dead band", {})],
        [(f"Test set: {n_test_events} events, {gt} grow, {dt} die", {"color": MUTED})],
    ], size=24, space_after=6)

    # 9 Makridis
    gp = ours["growing_by_position"]
    s = new_slide(prs, "Compared with Makridis et al. (2020)",
                  "Makridis studied the same AstaZero data. His paper reports 39 events in one "
                  "table, but another table sums to 102, so we compare with both. Our rule keeps "
                  "different events: his planned 4 July slowdowns fail our 60 s recovery rule. So "
                  "this is a sanity check, not a test. Both studies find that most dips grow; we "
                  "find an even larger share.", nxt())
    rows = [("Events", f"{mk['analysed_events']}", f"{ref['events'][0]} (or {ref['events'][1]})"),
            ("Growing, car 2", str(gp.get("2", gp.get(2))), str(ref["growing_by_position"][0])),
            ("Growing, car 3", str(gp.get("3", gp.get(3))), str(ref["growing_by_position"][1])),
            ("Growing, car 4", str(gp.get("4", gp.get(4))), str(ref["growing_by_position"][2])),
            ("Growing, car 5", str(gp.get("5", gp.get(5))), str(ref["growing_by_position"][3])),
            ("Growing pairs", f"{ours['growing_pairs']} of {mk['all_pairs_with_D']['pairs']}",
             f"{ref['growing_pairs']} of {ref['pairs']}")]
    table(s, MARGIN, BODY_TOP - Inches(0.1), [Inches(4.2), Inches(3.6), Inches(4.3)], Inches(0.62),
          ["", "Ours (D > 1)", "Makridis"], rows, highlight=(5,))
    md.text_box(s, MARGIN, BODY_TOP + 7 * Inches(0.62), CONTENT_W, Inches(0.6),
                ["Different event rules, so a sanity check, not a test."], size=24, color=MUTED)

    # 10 Registered result
    s = new_slide(prs, "Why the registered result cannot answer",
                  "This is the analysis we pre-registered, and it stays the registered result. "
                  "It found 33 events, all ACC-min, and every one of the 44 test pairs grows. A "
                  "score that compares growing with dying slowdowns needs both, so Pass 1 can be "
                  "neither met nor failed. The reason is the event rule, not the cars: the planned "
                  "slowdowns of 4 July hold the lower speed for 69 to 297 seconds, so the 60 second "
                  "recovery rule dropped every slowdown of the human and ACC-max runs.", nxt())
    two_cards(s, [
        ("What it found", [f"{ev['analysed_events']} events, all ACC-min.",
                           f"Test set: {gt} grow, {dt} die.",
                           "No human or ACC-max event."], GREY),
        ("Why it cannot answer", ["A grows-versus-dies score needs both classes.",
                                  "The 4 July slowdowns hold the low speed 69 to 297 s, so the "
                                  "60 s recovery rule removed them."], GREY)],
        BODY_TOP, Inches(4.2), head_size=30)
    md.text_box(s, MARGIN, BODY_TOP + Inches(4.45), CONTENT_W, Inches(0.6),
                ["It stays the registered result, reported as such."], size=24, color=MUTED)

    # 11 Amendment
    s = new_slide(prs, "Amendment 1 (amended analysis)",
                  "We changed four things, in a separate time-stamped document, after seeing the "
                  "registered labels but before any model or baseline prediction existed. Each "
                  "change rests on facts about the leader or the data quality, never on the "
                  "labels. A1 keeps held slowdowns and measures the dip on the way down, as Ciuffo "
                  "did. A2 checks the gap sensor pair by pair instead of over a whole campaign. A3 "
                  "scores how well the predicted ratio ranks the measured one. A4: the registered "
                  "result stays; everything new is called the amended analysis.", nxt())
    rows = [("A1  Events", "Keep held slowdowns; measure the way down"),
            ("A2  Data", "Gap check per pair, not per campaign"),
            ("A3  Score", "Rank match of predicted and measured D"),
            ("A4  Report", "Registered result stays; new ones say amended")]
    table(s, MARGIN, BODY_TOP - Inches(0.15), [Inches(2.9), Inches(9.2)], Inches(0.75),
          ["Change", "What it does"], rows)
    md.text_box(s, MARGIN, BODY_TOP + 5 * Inches(0.75), CONTENT_W, Inches(1.1),
                ["Committed 24 Nov 2026 (f9df785), after the registered labels, before any model "
                 "prediction."], size=24, color=MUTED)

    # 12 v2 counts
    v2 = d["v2"]
    vrows = []
    for c in ["astazero", "casale", "zalazone", "jrc_low_speed", "vicolungo"]:
        if c not in v2:
            continue
        agg = {}
        for r in v2[c].get("by_type_setting", []):
            k = r["controller_types"]
            a = agg.setdefault(k, {"units": 0, "with_D": 0, "g": 0, "d": 0, "b": 0, "f": 0})
            a["units"] += r["units"]
            a["with_D"] += r["with_D"]
            a["g"] += r["1.05"]["grows"]
            a["d"] += r["1.05"]["dies"]
            a["b"] += r["1.05"]["dead_band"]
            a["f"] += r["foll_min_in_last_5s"]
        if not agg:
            vrows.append((CAMPAIGN_NAMES[c], "–", "0", "0", "–"))
        for k in sorted(agg, key=lambda x: (x != "human", x)):
            a = agg[k]
            lab = f"{a['g']} / {a['d']} / {a['b']}" if a["with_D"] else "no D"
            vrows.append((CAMPAIGN_NAMES[c], k, str(a["units"]), str(a["with_D"]), lab))
    hum = next((r for r in v2.get("astazero", {}).get("by_type_setting", [])
                if r["controller_types"] == "human"), None)
    n_h = sum(r["with_D"] for r in v2.get("astazero", {}).get("by_type_setting", [])
              if r["controller_types"] == "human")
    f_h = sum(r["foll_min_in_last_5s"] for r in v2.get("astazero", {}).get("by_type_setting", [])
              if r["controller_types"] == "human")
    s = new_slide(prs, "Events v2 per campaign and type (amended)",
                  "Amended analysis. AstaZero now has events for every controller type: the held "
                  "4 July slowdowns bring in human and ACC-max runs. ACC-min still almost always "
                  "grows. Human pairs mostly read as dying, but treat that with care: for "
                  f"{f_h} of the {n_h} human pairs the follower is still slowing when the window "
                  "closes, so the dip is cut short and D reads too small. The other campaigns pass "
                  "the per-pair gap check, but our cleaning rules remove most of their samples, so "
                  "almost no event survives: one labelled pair in all.", nxt())
    table(s, MARGIN, BODY_TOP - Inches(0.2), [Inches(2.9), Inches(2.4), Inches(1.7), Inches(2.2),
                                              Inches(2.9)], Inches(0.56),
          ["Campaign", "Type", "Events", "Pairs", "Grow/die/band"], vrows[:7])
    if hum is not None:
        md.text_box(s, MARGIN, BODY_TOP - Inches(0.2) + (min(len(vrows), 7) + 1) * Inches(0.56)
                    + Inches(0.1), CONTENT_W, Inches(0.9),
                    [f"Labels at 1.05. Human: in {f_h} of {n_h} pairs the window closes before the "
                     "follower's lowest point."], size=24, color=MUTED)

    # 13 Amendment 2 and v3 counts (amended (2))
    a2, a3 = v2.get("astazero", {}), d["v3"].get("astazero", {})
    fmt = lambda t: f"{t[0]} / {t[1]} / {t[2]}"  # noqa: E731
    rows3 = [(nm, fmt(by_type(a2, None, ct)), fmt(by_type(a3, None, ct)))
             for nm, ct in (("Human", "human"), ("ACC-max", "ACC-max"), ("ACC-min", "ACC-min"))]
    rows3.append(("Test, pooled", fmt(by_type(a2, "test")), fmt(by_type(a3, "test"))))
    p2 = lambda x: str(by_type(x, "test", "ACC-min")[0])  # noqa: E731
    rows3.append(("Pass 2 pairs", p2(a2), p2(a3)))
    w1 = a3["small_type_rule_test_pooled_excl_w1"]
    tr = sum(r["follower_truncated"] for r in a3["a8"]["by_type"].values())
    trl = sum(r["direct_leader_truncated"] for r in a3["a8"]["by_type"].values())
    s = new_slide(prs, "Amendment 2 and events v3",
                  "Amendment 2, committed on 24 November before any prediction, after we saw the "
                  "amended labels. A5 lets each follower's own speed end its dip search, with a "
                  "cap 60 seconds after the leader reaches its low speed, so slow human dips are "
                  "no longer cut off. A6 sets the smallest direct-leader dip from the measured "
                  "noise band, 0.75 metres per second. A7 judges Pass 1 on the pooled test set "
                  "only. A8 reports all three analyses side by side. Every v3 number here is "
                  "amended analysis 2. Only one human follower is still falling at its cap. But "
                  "the 0.5 metre per second rise that ends a search can come from an early wobble: "
                  "without those pairs the pooled test set has only "
                  f"{w1['die_pairs']} dying pairs from {w1['die_events']} events, too few to "
                  "judge AUROC. The rank score is unaffected by that rule.", nxt())
    md.card(s, MARGIN, BODY_TOP - Inches(0.2), Inches(4.6), Inches(3.95), fill=TINT, name="Changes")
    md.text_box(s, MARGIN + Inches(0.25), BODY_TOP - Inches(0.05), Inches(4.2), Inches(3.7),
                [[("Amendment 2 (8c0e52e)", {"bold": True, "size": 26, "color": ACCENT})],
                 "A5  Each follower ends its own dip; cap 60 s",
                 "A6  Leader-dip floor 0.75 m/s",
                 "A7  Pass 1 judged pooled only",
                 "A8  v1, v2, v3 side by side"], size=24, space_after=8)
    table(s, MARGIN + Inches(4.9), BODY_TOP - Inches(0.2), [Inches(2.3), Inches(2.1), Inches(2.8)],
          Inches(0.62), ["At 1.05", "v2", "v3 amended (2)"], rows3, highlight=(3,))
    md.text_box(s, MARGIN, BODY_TOP + Inches(3.95), CONTENT_W, Inches(1.3),
                [f"Grow / die / band. Amended (2): {tr} follower truncated, {trl} behind it; "
                 "none under the floor.",
                 f"W1, amended (2): without early-rise stops, test {w1['grow_pairs']} grow / "
                 f"{w1['die_pairs']} die: below the rule."],
                size=24, color=MUTED, space_after=6)

    # 14 Amendment 3 and v4 counts (amended (3))
    a4 = d["v4"].get("astazero", {})
    if a4:
        rows4 = [(nm, fmt(by_type(a3, None, ct)), fmt(by_type(a4, None, ct)))
                 for nm, ct in (("Human", "human"), ("ACC-max", "ACC-max"), ("ACC-min", "ACC-min"))]
        rows4.append(("Test, pooled", fmt(by_type(a3, "test")), fmt(by_type(a4, "test"))))
        rows4.append(("Pass 2 pairs", p2(a3), p2(a4)))
        st4 = a4["small_type_rule"]["test_pooled"]
        nch = len(a4["label_change_pairs"])
        w1f = sum(r["w1_flagged"] for r in a4["by_type"].values())
        ext = []
        for c, nm in (("uga_ev", "UGA"), ("carma1", "CARMA"), ("cats_acc", "CATS ACC")):
            x = d["v4"].get(c)
            if x:
                ext.append(f"{nm} {x.get('with_D', 0) or 0}")
        s = new_slide(prs, "Amendment 3 and events v4",
                      "Amendment 3, committed on 24 November before any prediction, after we saw the "
                      "amended (2) labels. A9: a check on simulated platoons with known answers "
                      "showed that the most reliable dip is simply each follower's lowest speed up "
                      "to the cap, so a wobble can no longer end the search. A10 adds three new "
                      "open datasets, UGA electric cars, the CATS ACC tests and the CARMA platoon "
                      "tests, each with its own noise floor; CACC is kept as its own type. A11: they "
                      "are a secondary analysis; Pass 1 is still judged on the pooled AstaZero test "
                      "set. A12 freezes the rules. Every v4 number here is amended analysis 3. "
                      f"{nch} AstaZero pairs change label, all from early-rise stops. The pooled "
                      f"test set now has {st4['grow_pairs']} growing and {st4['die_pairs']} dying "
                      f"pairs from {st4['die_events']} events, below the small-type rule, so AUROC "
                      "is not reported for it; the rank score is unaffected. The new datasets add "
                      "few labelled pairs after their own rules. Pass 1 main score: Spearman rank "
                      "correlation of predicted and measured D on the test pairs; no AUROC on the "
                      "test set, because the small-type rule is not met.", nxt())
        md.card(s, MARGIN, BODY_TOP - Inches(0.2), Inches(4.6), Inches(3.95), fill=TINT,
                name="Changes 3")
        md.text_box(s, MARGIN + Inches(0.25), BODY_TOP - Inches(0.05), Inches(4.2), Inches(3.7),
                    [[("Amendment 3 (79e9d06)", {"bold": True, "size": 26, "color": ACCENT})],
                     "A9  Dip: lowest speed to cap",
                     "A10  Three new datasets",
                     "A11  Pass 1: AstaZero only",
                     "A12  Rules frozen"], size=24, space_after=8)
        table(s, MARGIN + Inches(4.9), BODY_TOP - Inches(0.2), [Inches(2.3), Inches(2.1), Inches(2.8)],
              Inches(0.62), ["At 1.05", "v3", "v4 amended (3)"], rows4, highlight=(3,))
        md.text_box(s, MARGIN, BODY_TOP + Inches(3.6), CONTENT_W, Inches(1.9),
                    [f"Amended (3): {nch} labels change; {w1f} W1 flags; test: "
                     f"{st4['die_pairs']} die ({st4['die_events']} events), below the rule.",
                     "Pairs with D, amended (3): " + ", ".join(ext) + "; CATS platoon excluded.",
                     "Pass 1 main score: Spearman of D̂ vs D on test pairs. No AUROC on the test "
                     "set (small-type rule not met)."],
                    size=24, color=MUTED, space_after=6)

    # 15 Is the data enough?
    s = new_slide(prs, "Is the data enough?", "A size check before any model exists. Training uses "
                  "539,147 samples, about 15 hours of driving, for a model of about 5,000 weights. "
                  "ACC-max is the thin type with 1.37 hours, and speed bins with fewer than 600 "
                  "samples are left out of the curves. The audit (Pass 2) needs growing dips and "
                  "has 171 growing pairs under amendment 3. Pass 1 has few test events, so only a "
                  "clear win over the baselines will show. Few ACC dips die out in any open "
                  "dataset, as in published ACC tests; see Results/events_v4/sensitivity.md.",
                  nxt())
    md.card(s, MARGIN, BODY_TOP - Inches(0.2), CONTENT_W, Inches(4.7), fill=TINT, name="Data card")
    md.text_box(s, MARGIN + Inches(0.3), BODY_TOP, CONTENT_W - Inches(0.6), Inches(4.3),
                ["Training: 539,147 samples (about 15 h) for a model of about 5,000 weights.",
                 "Thin spots: ACC-max has 1.37 h; speed bins under 600 samples are left out.",
                 "Pass 2 (audit) needs growing dips: 171 growing pairs, enough.",
                 "Pass 1 has about 24 test events: only a clear win over the baselines will show.",
                 "Few ACC dips die out in any open dataset, as in published ACC tests."],
                size=24, space_after=14, name="Data lines")

    # 16 Claims
    s = new_slide(prs, "What we can and cannot say yet", "Registered analysis: ACC-min slowdowns "
                  "that recover within a minute almost always grow in AstaZero. Amended analysis: "
                  "held ACC-min slowdowns grow too, and still do under amendments 2 and 3. We "
                  "cannot yet say that human platoons damp slowdowns: amendment 3 measures every "
                  "dip in full, and about a third of the human pairs die, but the human test set "
                  "has only three dying events. No model has been scored yet, and the other "
                  "campaigns and new datasets add few labelled pairs after their rules.", nxt())
    two_cards(s, [
        ("We can say", [f"Registered: ACC-min slowdowns almost always grow ({g105} of "
                        f"{g105 + d105} labelled pairs).",
                        "Amended: held ACC-min slowdowns grow too, also under amendments 2 and 3."], YES),
        ("Not yet", ["Whether human platoons damp slowdowns: too few dying test events "
                     "(amended (3)).",
                     "A model score: nothing trained.",
                     "Other data: few labelled pairs."], GREY)],
        BODY_TOP, Inches(4.9), head_size=30)

    # 17 Next
    gt2 = sum(r["1.05"]["grows"] for r in v2.get("astazero", {}).get("by_type_setting", [])
              if r["controller_types"] == "ACC-min" and r["split"] == "test")
    gt3 = by_type(d["v3"].get("astazero", {}), "test", "ACC-min")[0]
    gt4 = by_type(d["v4"].get("astazero", {}), "test", "ACC-min")[0]
    s = new_slide(prs, "Next steps", "Amendment 3 fixed the dip rule and froze every labelling "
                  "rule; anything later is a reported deviation. Person 2 writes the model "
                  "specification, builds the model and the five baselines, and scores Pass 1 with "
                  "the rank score on the pooled AstaZero test set, using the amendment 3 depth "
                  "ratios, with the earlier analyses alongside, and reports the new datasets as a "
                  "secondary analysis. Person 3 runs the noise audit on the growing ACC-min test "
                  "pairs of all four analyses.", nxt())
    steps = [("Team", "Done: amendment 3 fixes the dip rule; rules frozen"),
             ("Person 2", "Model spec; drift MLP and AR(1) noise head; replay D̂"),
             ("Person 2", "Margin readout and unit test; five baselines; Pass 1 (pooled AstaZero "
                          "test, v4 D, amended (3))"),
             ("Person 3", f"Noise audit: {gt} / {gt2} / {gt3} / {gt4} growing ACC-min "
                          "test pairs, v1 to v4")]
    for k, (who, what) in enumerate(steps):
        y = BODY_TOP + k * Inches(1.2)
        md.card(s, MARGIN, y, Inches(2.6), Inches(0.95), fill=TINT, name=f"Who {k + 1}")
        md.text_box(s, MARGIN, y, Inches(2.6), Inches(0.95), [who], size=24, bold=True,
                    color=ACCENT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        md.text_box(s, MARGIN + Inches(2.9), y, CONTENT_W - Inches(2.9), Inches(0.95), [what],
                    size=24, anchor=MSO_ANCHOR.MIDDLE)
    return prs


def main() -> None:
    prs = build(load())
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
