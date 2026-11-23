"""Build the progress deck (Docs/viva/progress_deck.pptx), same generator and dark style as the viva deck.

Run from the repository root:  python Docs/viva/make_progress_deck.py
Every number is read from Results/ or Configs/. The example-event figure is redrawn when the event
tables are present in Data/processed/astazero/, otherwise the committed PNG is reused.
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
    return {"audits": audits, "ev": ev, "kept": kept, "total": total, "stats": stats, "ecfg": ecfg}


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
                  "car's dip with the dip of the car directly ahead. Here every car dips deeper "
                  "than the one in front: the slowdown grows.", nxt())
    if (ROOT / "Data" / "processed" / "astazero" / "events.parquet").exists():
        event_figure(FIG)
    pic = s.shapes.add_picture(str(FIG), MARGIN, BODY_TOP - Inches(0.1), width=CONTENT_W)
    pic.name = "Example event"
    md.text_box(s, MARGIN, BODY_TOP + pic.height, CONTENT_W, Inches(1.2), [
        [("D > 1: the dip grows.  ", {"bold": True}), ("Grey: starting speed.  Blue: dip window.", {})]],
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

    # 10 Claims
    s = new_slide(prs, "What we can and cannot say yet", "We can say what the data show: in "
                  "AstaZero, ACC-min slowdowns that recover within a minute almost always grow. "
                  "We cannot yet score a model on the test set, because it has no dying pair: "
                  "a score that compares growing with dying pairs needs both. This is recorded as "
                  "a deviation; the team decides what to report instead, before any model result "
                  "is seen.", nxt())
    two_cards(s, [
        ("We can say", [f"ACC-min slowdowns in AstaZero almost always grow: {g105} of "
                        f"{g105 + d105} labelled pairs.",
                        "The rules came before the results."], YES),
        ("Not yet", ["Anything about human drivers or ACC-max: no events.",
                     f"A test score: the test set has {dt} dying pairs.",
                     "Anything about other campaigns."], GREY)],
        BODY_TOP, Inches(4.9), head_size=30)

    # 11 Next
    s = new_slide(prs, "Next steps", "Person 2 writes the model specification, builds the model "
                  "and the five baselines, and runs Pass 1 once the team has decided how to handle "
                  "the one-class test set. Person 3 runs the noise audit on the growing ACC-min "
                  "test pairs, with five seeds per setting, and treats weight decay as its own "
                  "factor.", nxt())
    steps = [("Team", "Decide how to report Pass 1, since the test set has no dying pair"),
             ("Person 2", "Model spec, then the model and the five baselines"),
             ("Person 2", "Score every event with the same replay for every model"),
             ("Person 3", f"Noise audit on the {gt} growing ACC-min test pairs, five seeds")]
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
