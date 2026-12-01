"""Build the viva deck (Docs/viva/viva_21nov.pptx, dark mode) and its figure.

Run from the repository root:  python Docs/viva/make_deck.py
Reads Results/stats/stats.json. Redraws the raw-speed figure if the AstaZero files are present in
Data/raw/astazero, otherwise reuses Docs/viva/figures/raw_speeds.png. Computes no events, D or labels.
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Docs" / "viva"
FIG_DIR = OUT_DIR / "figures"
DECK = OUT_DIR / "viva_21nov.pptx"
RAW_FILE = ROOT / "Data" / "raw" / "astazero" / "ASta_040719_platoon8.csv"
WINDOW = (330.0, 450.0)  # s, chosen by eye from the full run: a visible leader slowdown

FONT = "Calibri"
MONO = "Courier New"
# Dark mode
BG = RGBColor(0x16, 0x19, 0x1D)        # slide background
INK = RGBColor(0xF0, 0xEF, 0xEC)       # primary text
MUTED = RGBColor(0xC3, 0xC2, 0xB7)     # secondary text
ACCENT = RGBColor(0x5B, 0x9E, 0xEB)    # accent: text on cards, and fills under dark text
ON_ACCENT = RGBColor(0x10, 0x13, 0x17)  # text on accent fills
TINT = RGBColor(0x1F, 0x2A, 0x38)      # dark blue tint, for cards
GREY_TINT = RGBColor(0x26, 0x29, 0x2E)
YES_TINT = RGBColor(0x1C, 0x3B, 0x2F)
RULE = RGBColor(0x5A, 0x5E, 0x66)      # arrows, axis lines
FOOTER = "Group 7 · AI3001 Deep Learning"

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
CONTENT_W = W - 2 * MARGIN
TITLE_TOP, TITLE_H = Inches(0.45), Inches(0.9)
BODY_TOP = Inches(1.55)
FOOTER_TOP = Inches(6.95)


# ---------------------------------------------------------------- figure
def raw_speed_figure(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(RAW_FILE, skiprows=5)
    w = df[(df["Time"] >= WINDOW[0]) & (df["Time"] <= WINDOW[1])]
    colors = ["#f0efec", "#3987e5", "#d95926", "#199e70", "#c98500"]  # dark-mode steps
    labels = ["Car 1 (leader)", "Car 2", "Car 3", "Car 4", "Car 5"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16})
    fig, ax = plt.subplots(figsize=(11.6, 4.3), dpi=200)
    for i in range(5):
        ax.plot(w["Time"], w[f"Speed{i + 1}"], color=colors[i], lw=3.0 if i == 0 else 2.0,
                label=labels[i], zorder=5 - i)
    ax.set_xlim(*WINDOW)
    ax.set_xlabel("Time in run (s)", color="#c3c2b7")
    ax.set_ylabel("Speed (m/s)", color="#c3c2b7")
    ax.set_title("ACC-min run, 4 Jul (platoon8), 330 to 450 s", loc="left", color="#f0efec",
                 fontsize=16)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#5a5e66")
    ax.tick_params(colors="#c3c2b7")
    ax.grid(axis="y", color="#2e3238", lw=0.8)
    ax.set_facecolor("#16191d")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor="#f0efec")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="#16191d")
    plt.close(fig)


# ---------------------------------------------------------------- helpers
def text_box(slide, x, y, w, h, paragraphs, size=24, color=INK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, font=FONT, space_after=8, name=None):
    """paragraphs: list of str or list of runs [(text, {bold, color, size, italic})]."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        for txt, opt in runs:
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = opt.get("font", font)
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", False)
            f.color.rgb = opt.get("color", color)
    return tb


def card(slide, x, y, w, h, fill=TINT, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def new_slide(prs, title, notes, number):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if title:
        text_box(s, MARGIN, TITLE_TOP, CONTENT_W, TITLE_H, [title], size=36, bold=True,
                 anchor=MSO_ANCHOR.MIDDLE, name="Title")
    text_box(s, MARGIN, FOOTER_TOP, Inches(8), Inches(0.4), [FOOTER], size=14, color=MUTED,
             name="Footer")
    text_box(s, W - MARGIN - Inches(1), FOOTER_TOP, Inches(1), Inches(0.4), [str(number)], size=14,
             color=MUTED, align=PP_ALIGN.RIGHT, name="Slide number")
    s.notes_slide.notes_text_frame.text = notes
    return s


def numbered_circle(slide, x, y, d, label, fill=ACCENT):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(24), True, ON_ACCENT
    return c


# ---------------------------------------------------------------- slides
def build(stats: dict, fig_path: Path) -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    n = 0

    def nxt():
        nonlocal n
        n += 1
        return n

    hours = {k: stats["time_per_type"][k]["pair_table_follower_hours"]
             for k in ("human", "ACC-min", "ACC-max")}
    sd_min_within = stats["speed_sd"]["ACC-min"]["speed_sd_within_chunk"]

    # 1 Title
    s = new_slide(prs, None, "Open with the question in one sentence, then the promise: a model "
                  "trained on real platoon data, judged on whether it predicts growth.", nxt())
    text_box(s, MARGIN, Inches(2.0), CONTENT_W, Inches(2.2),
             ["Do slowdowns grow? Predicting phantom jams from real platoon data"],
             size=44, bold=True, anchor=MSO_ANCHOR.BOTTOM, name="Deck title")
    text_box(s, MARGIN, Inches(4.45), CONTENT_W, Inches(1.2),
             ["We learn how real cars follow each other, then test whether the model can tell "
              "which slowdowns will grow."], size=26, color=MUTED, name="Promise")

    # 2 The question
    s = new_slide(prs, "The question", "Two questions. First, prediction: does a slowdown grow as "
                  "it travels back through five cars? Second, an audit: GNS-style training noise "
                  "may make an unstable platoon look stable.", nxt())
    car_w, car_h, gap = Inches(1.6), Inches(0.75), Inches(0.55)
    total = 5 * car_w + 4 * gap
    x0 = (W - total) // 2
    y_car = Inches(1.75)
    for i in range(5):
        x = x0 + (4 - i) * (car_w + gap)  # leader on the right, driving right
        c = card(s, x, y_car, car_w, car_h, fill=ACCENT if i == 0 else TINT, name=f"Car {i + 1}")
        tf = c.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = "Leader" if i == 0 else f"Car {i + 1}"
        r.font.name, r.font.size, r.font.bold = FONT, Pt(24), True
        r.font.color.rgb = ON_ACCENT if i == 0 else INK
    arrow = s.shapes.add_shape(MSO_SHAPE.LEFT_ARROW, x0 + Inches(0.4), y_car + car_h + Inches(0.2),
                               total - Inches(0.8), Inches(0.4))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = RULE
    arrow.line.fill.background()
    arrow.shadow.inherit = False
    arrow.name = "Slowdown travels back"
    text_box(s, x0, y_car + car_h + Inches(0.65), total, Inches(0.5),
             ["A slowdown at the front travels back"], size=24, color=MUTED, align=PP_ALIGN.CENTER)
    col_w = (CONTENT_W - Inches(0.4)) // 2
    y_q = Inches(4.05)
    for j, (head, body) in enumerate([
        ("1  Predict", "Does a slowdown at the front of a platoon of five cars grow as it passes back?"),
        ("2  Audit", "Does standard GNS training noise hide that instability?"),
    ]):
        x = MARGIN + j * (col_w + Inches(0.4))
        card(s, x, y_q, col_w, Inches(2.5), fill=GREY_TINT, name=f"Question {j + 1}")
        text_box(s, x + Inches(0.3), y_q + Inches(0.25), col_w - Inches(0.6), Inches(2.1),
                 [[(head, {"bold": True, "size": 28, "color": ACCENT})], body], size=24)

    # 3 Data
    s = new_slide(prs, "Data: openACC AstaZero", "All 10 platoon runs of the AstaZero campaign. "
                  "Hours are follower-hours in the cleaned pair table (four followers per run).", nxt())
    left_w = Inches(5.3)
    text_box(s, MARGIN, BODY_TOP + Inches(0.2), left_w, Inches(4.8), [
        "10 runs on a test track, 2 days",
        "5 cars, one fixed ACC leader",
        "OxTS differential GPS at 10 Hz",
        "Open data, CC BY 4.0",
    ], size=26, space_after=18)
    cd = CategoryChartData()
    cd.categories = ["Human", "ACC-min", "ACC-max"]
    cd.add_series("Follower hours", [round(hours[k], 2) for k in ("human", "ACC-min", "ACC-max")])
    cx = MARGIN + left_w + Inches(0.4)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, cx, BODY_TOP, W - MARGIN - cx,
                            Inches(5.1), cd)
    gf.name = "Follower hours per controller type"
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = "Follower hours per controller type"
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
    tr.size, tr.bold, tr.name, tr.color.rgb = Pt(24), False, FONT, INK
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = '0.00" h"', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name, dl.font.color.rgb = Pt(24), FONT, INK
    ser = plot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = ACCENT
    ca = ch.category_axis
    ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(24), FONT
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RULE
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.maximum_scale = 12.5
    va.minimum_scale = 0

    # 4 Raw recording
    s = new_slide(prs, "A raw recording", "Five speed traces straight from the file, no cleaning. "
                  "The leader slows from about 27 to 14 m/s; the followers' traces respond in turn. "
                  "This window was picked by eye; it is not an extracted event.", nxt())
    pic = s.shapes.add_picture(str(fig_path), MARGIN, BODY_TOP, width=CONTENT_W)
    pic.name = "Raw speeds, five cars"
    text_box(s, MARGIN, BODY_TOP + pic.height + Inches(0.15), CONTENT_W, Inches(0.55),
             [[("Raw recording, not an extracted event.", {"italic": True})]], size=24,
             color=MUTED, name="Caption")

    # 5 Data audit
    s = new_slide(prs, "Data audit: the files are clean", "Every claim here was checked on the raw "
                  "files; details in Docs/data_audit.md.", nxt())
    items = [
        ("10 of 10", "files clean: 45 columns, no missing values, no time gaps"),
        ("ACC", "drives the leader, even in the two manual runs"),
        ("r ≥ 0.999", "gap change matches the speed difference"),
        ("15.60 h", "in the files vs 15.59 h ACC in openACC: all of AstaZero is here"),
    ]
    cw, chh, g = (CONTENT_W - Inches(0.4)) // 2, Inches(2.4), Inches(0.4)
    for k, (big, small) in enumerate(items):
        x = MARGIN + (k % 2) * (cw + g)
        y = BODY_TOP + (k // 2) * (chh + Inches(0.3))
        card(s, x, y, cw, chh, name=f"Audit card {k + 1}")
        text_box(s, x + Inches(0.3), y + Inches(0.2), cw - Inches(0.6), chh - Inches(0.35),
                 [[(big, {"bold": True, "size": 40, "color": ACCENT})], small], size=24,
                 space_after=4)

    # 6 Pair table
    s = new_slide(prs, "Pair table: one row per follower per 0.1 s", "Each row pairs a follower "
                  "with the car directly ahead. Four cleaning rules; together they drop 0.1% of "
                  "rows.", nxt())
    sw = Inches(4.3)
    card(s, MARGIN, BODY_TOP, sw, Inches(5.0), name="Stat card")
    text_box(s, MARGIN + Inches(0.3), BODY_TOP + Inches(0.5), sw - Inches(0.6), Inches(4.2), [
        [("539,147", {"bold": True, "size": 54, "color": ACCENT})],
        "rows",
        [("99.9%", {"bold": True, "size": 54, "color": ACCENT})],
        "of the raw rows kept",
    ], size=26, space_after=6)
    rx = MARGIN + sw + Inches(0.5)
    rw = W - MARGIN - rx
    rules = [
        "Gap kept between 0.5 and 120 m",
        "Cut into 60 s chunks; shorter pieces dropped",
        "Savitzky–Golay acceleration, 11 samples",
        "Gap change must match the speed difference within 0.2 m/s",
    ]
    for k, rule in enumerate(rules):
        y = BODY_TOP + Inches(0.15) + k * Inches(1.22)
        numbered_circle(s, rx, y, Inches(0.6), str(k + 1))
        text_box(s, rx + Inches(0.85), y - Inches(0.05), rw - Inches(0.85), Inches(1.05), [rule],
                 size=24, anchor=MSO_ANCHOR.TOP)

    # 7 Splits
    s = new_slide(prs, "Splits: which controller types can each option test?",
                  "Human driving is two runs and ACC-max is one run, so holding out whole runs "
                  "cannot test ACC-max. The proposed primary adds a time block at the end of the "
                  "ACC-max run, with a 60 s buffer. Leave-one-vehicle-out also tests all three "
                  "types, but neighbouring cars share the same slowdowns, so it is reported "
                  "separately.", nxt())
    cols = ["Option", "Human", "ACC-min", "ACC-max"]
    rows = [
        ("By run (hold out whole runs)", "Yes", "Yes", "No"),
        ("By day (test on 5 Jul)", "No", "Yes", "No"),
        ("Leave one vehicle out", "Yes", "Yes", "Yes"),
        ("By run + time blocks", "Yes", "Yes", "Yes"),
    ]
    c0w = Inches(5.6)
    cwid = (CONTENT_W - c0w) // 3
    rh = Inches(0.66)
    y0 = BODY_TOP
    card(s, MARGIN - Inches(0.1), y0 + 4 * rh + Inches(0.12) - Inches(0.06),
                     CONTENT_W + Inches(0.2), rh + Inches(0.12), fill=TINT, name="Proposed row")
    for j, h in enumerate(cols):
        x = MARGIN if j == 0 else MARGIN + c0w + (j - 1) * cwid
        text_box(s, x, y0, c0w if j == 0 else cwid, rh, [h], size=24, bold=True, color=MUTED,
                 align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    for i, row in enumerate(rows):
        y = y0 + (i + 1) * rh + Inches(0.12)
        for j, val in enumerate(row):
            if j == 0:
                text_box(s, MARGIN, y, c0w, rh, [val], size=24, bold=(i == 3),
                         anchor=MSO_ANCHOR.MIDDLE)
                continue
            x = MARGIN + c0w + (j - 1) * cwid + Inches(0.25)
            cell = card(s, x, y + Inches(0.08), cwid - Inches(0.5), rh - Inches(0.16),
                        fill=YES_TINT if val == "Yes" else GREY_TINT, name=f"{row[0]} {cols[j]}")
            tf = cell.text_frame
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_top = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name, r.font.size, r.font.bold = FONT, Pt(24), val == "Yes"
            r.font.color.rgb = INK if val == "Yes" else MUTED
    text_box(s, MARGIN, y0 + 5 * rh + Inches(0.45), CONTENT_W, Inches(1.3), [
        [("Proposed primary: by run + time blocks. ", {"bold": True}),
         ("The only option that tests all three types without the test slowdowns appearing in "
          "training. Leave one vehicle out is reported separately.", {})]],
             size=24)

    # 8 Proposed decisions
    s = new_slide(prs, "Proposed decisions", "These are proposals. The team agrees or changes them, "
                  "then they are frozen in the pre-registration before any event is extracted.",
                  nxt())
    text_box(s, MARGIN, BODY_TOP - Inches(0.15), CONTENT_W, Inches(0.5),
             ["To be agreed by the team, then frozen in the pre-registration"], size=24,
             color=MUTED, name="Subtitle")
    dec = [
        ("Event", "Leader falls ≥ 2 m/s within 10 s, returns to within 1 m/s inside 60 s"),
        ("Dip size", "Each car's drop from its own 5 s starting mean"),
        ("Label", "Grows if D > 1.05, dies if D < 0.95; also reported at 1.00, 1.02 and 1.05"),
        ("Noise", f"Levels as % of the ACC-min within-chunk speed SD ({sd_min_within:.2f} m/s)"),
        ("Per type", "Pass 1 within a type only if it has ≥ 10 growing and ≥ 10 dying events"),
    ]
    lw = Inches(2.3)
    for k, (lab, txt) in enumerate(dec):
        y = BODY_TOP + Inches(0.5) + k * Inches(0.98)
        card(s, MARGIN, y, lw, Inches(0.8), fill=TINT, name=f"Decision {k + 1} label")
        text_box(s, MARGIN, y, lw, Inches(0.8), [lab], size=24, bold=True, color=ACCENT,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text_box(s, MARGIN + lw + Inches(0.3), y - Inches(0.05), CONTENT_W - lw - Inches(0.3),
                 Inches(0.9), [txt], size=24, anchor=MSO_ANCHOR.MIDDLE)

    # 9 Pass tests
    s = new_slide(prs, "Two pass tests", "Pass 1 asks whether the model predicts growth at all. "
                  "Pass 2 asks whether GNS-style noise flips the verdict on growing events while "
                  "plain noise does not.", nxt())
    pw = (CONTENT_W - Inches(0.5)) // 2
    for j, (head, big, body) in enumerate([
        ("Pass 1: prediction", "AUROC ≥ 0.75",
         "or balanced accuracy ≥ 0.70, and beats all five baselines, overall, and within each type "
         "that meets the slide 8 count rule"),
        ("Pass 2: noise audit", "> 50% read stable",
         "of growing events, with GNS noise somewhere in 3 to 7% of speed SD; plain noise stays "
         "under 20% at 10%; in at least 3 seeds"),
    ]):
        x = MARGIN + j * (pw + Inches(0.5))
        card(s, x, BODY_TOP + Inches(0.3), pw, Inches(4.0), name=f"Pass {j + 1}")
        text_box(s, x + Inches(0.35), BODY_TOP + Inches(0.6), pw - Inches(0.7), Inches(3.5), [
            [(head, {"bold": True, "size": 28})],
            [(big, {"bold": True, "size": 44, "color": ACCENT})],
            body,
        ], size=24, space_after=14)

    # 10 Plan
    s = new_slide(prs, "Plan", "Order matters: nothing touches events until the pre-registration "
                  "is committed.", nxt())
    steps = [
        "Agree and commit the pre-registration",
        "Extract events and depth ratios; compare the count with Makridis "
        "(39 events, though his Table 2 sums to 102)",
        "Person 2 builds the model and baselines",
        "Person 3 runs the noise audit and the partial-correction fix",
    ]
    step_y = [0.0, 0.85, 2.05, 2.9]  # step 2 runs to two lines
    for k, st in enumerate(steps):
        y = BODY_TOP + Inches(step_y[k])
        numbered_circle(s, MARGIN, y, Inches(0.6), str(k + 1))
        text_box(s, MARGIN + Inches(0.85), y - Inches(0.05), CONTENT_W - Inches(0.85),
                 Inches(0.9), [st], size=24)
    ry = BODY_TOP + Inches(3.95)
    card(s, MARGIN, ry, CONTENT_W, Inches(1.2), fill=GREY_TINT, name="Risk")
    text_box(s, MARGIN + Inches(0.3), ry + Inches(0.1), CONTENT_W - Inches(0.6), Inches(1.0), [
        [("Risk: ", {"bold": True}),
         ("few \"dies\" events. Fallback: pool ZalaZONE's long-gap runs.", {})]],
             size=24, anchor=MSO_ANCHOR.MIDDLE)

    # 11 Where it lives
    s = new_slide(prs, "Where it lives", "Everything is in the private repository; the two "
                  "documents carry the detail behind these slides.", nxt())
    text_box(s, MARGIN, BODY_TOP, CONTENT_W, Inches(0.6),
             [[("Private GitHub repository: ", {}), ("phantom-jam-gns", {"font": MONO, "bold": True})]],
             size=26)
    docs = [
        ("Docs/data_audit.md", "Every file check, drop counts, splits and statistics"),
        ("Docs/prereg_draft.md", "The proposals the team still has to agree"),
    ]
    dw = (CONTENT_W - Inches(0.5)) // 2
    for j, (path, desc) in enumerate(docs):
        x = MARGIN + j * (dw + Inches(0.5))
        y = BODY_TOP + Inches(1.0)
        card(s, x, y, dw, Inches(2.3), name=f"Doc {j + 1}")
        text_box(s, x + Inches(0.3), y + Inches(0.3), dw - Inches(0.6), Inches(1.8), [
            [(path, {"font": MONO, "bold": True, "size": 24, "color": ACCENT})], desc],
                 size=24, space_after=14)
    text_box(s, MARGIN, BODY_TOP + Inches(3.75), CONTENT_W, Inches(1.0), [
        [("Results/stats/", {"font": MONO, "bold": True}),
         (" holds the statistics as JSON. The data are never committed.", {})]], size=24)
    return prs


def main() -> None:
    stats = json.loads((ROOT / "Results" / "stats" / "stats.json").read_text())
    fig = FIG_DIR / "raw_speeds.png"
    if RAW_FILE.exists():
        raw_speed_figure(fig)
    elif not fig.exists():
        raise FileNotFoundError(f"need {RAW_FILE} or an existing {fig}")
    prs = build(stats, fig)
    prs.save(DECK)
    print(f"wrote {DECK} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
