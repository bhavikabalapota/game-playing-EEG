"""Build the single M2 slide (python-pptx)."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAVY = RGBColor(0x1B, 0x26, 0x3B); SLATE = RGBColor(0x4A, 0x55, 0x68)
ORANGE = RGBColor(0xE0, 0x6C, 0x1F); LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
TINT = RGBColor(0xFD, 0xF1, 0xE8); WHITE = RGBColor(0xFF, 0xFF, 0xFF); GREY = RGBColor(0x6B, 0x72, 0x80)
FONT = "Calibri"

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])

def text(x, y, w, h, runs, size=12, color=NAVY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, 0)
    paras = runs if isinstance(runs[0], list) else [runs]
    for i, pr in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        for r in pr:
            if isinstance(r, str): r = (r, {})
            run = p.add_run(); run.text = r[0]; f = run.font
            f.name = FONT; f.size = Pt(r[1].get("size", size)); f.bold = r[1].get("bold", bold)
            f.color.rgb = r[1].get("color", color); f.italic = r[1].get("italic", False)
        p.space_after = Pt(r[1].get("after", 2) if isinstance(r, tuple) else 2)
    return tb

# ---------- header ----------
text(0.45, 0.28, 9.6, 0.5, [("M2 · Processing pipeline", {"bold": True, "size": 28})])
text(0.45, 0.80, 9.6, 0.3, [("Game playing · Cavanagh & Castellanos (2016), NeuroImage 133 · OpenNeuro ds003517 · 17 subjects, 63-ch BrainVision, 500 Hz",
                             {"size": 12, "color": GREY})])
# research question card
rq = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(1.22), Inches(12.43), Inches(0.62))
rq.adjustments[0] = 0.15; rq.fill.solid(); rq.fill.fore_color.rgb = NAVY; rq.line.fill.background(); rq.shadow.inherit = False
text(0.7, 1.22, 12.0, 0.62, [("Research question  ", {"bold": True, "color": ORANGE, "size": 14}),
     ("Do goal-relevant game events (crashes, missile hits) evoke the same P3 salience response as oddball targets, "
      "and do missile hits look like gambling wins (reward positivity)?", {"color": WHITE, "size": 14})],
     anchor=MSO_ANCHOR.MIDDLE)

# ---------- pipeline table ----------
rows = [
    ("Step", "Authors (EEGLAB 12 / MATLAB, released scripts)", "Ours (MNE-Python + MNE-BIDS)"),
    ("Channels & reference", "Drop EOG, TP9/TP10, FT9/FT10 → 60 ch; recover CPz; average ref",
     "Keep all 63 + recovered CPz; average ref; VEOG/HEOG kept as EOG for ICA"),
    ("Filtering", "Applied to epochs: 0.1 Hz HP (FFT) + 20 Hz LP",
     "Continuous data: 0.1–30 Hz zero-phase FIR + 60 Hz notch (clear line peak)"),
    ("Events", "Repeated wall/star hits < 500 ms removed; 40 ms trigger delay shifted post hoc",
     "Same de-duplication + 40 ms onset correction; also tag events that overlap within ±500 ms"),
    ("Bad channels", "FASTER + pop_rejchan (z > 3) → spherical interpolation",
     "PyPREP (RANSAC, deviation, correlation) + visual check → spherical interpolation"),
    ("Ocular artifacts", "Infomax ICA on epochs; blink/HEOG ICs from ADJUST, VEOG corr. & template, then manual pick",
     "Picard ICA on 1 Hz high-passed continuous copy; EOG ICs via find_bads_eog + ICLabel (automated)"),
    ("Epochs & rejection", "−2 to 2 s, baseline −500 to −300 ms; FASTER epoch z > 3",
     "−0.2 to 0.8 s, baseline −200 to 0 ms; autoreject (local thresholds)"),
    ("Analysis", "ERP + wavelet TF at Cz; classifier trained on oddball/gambling, weights transferred to game events",
     "P3 (Pz, 300–500 ms) & RewP (FCz, 250–350 ms) per event; overlap-corrected rERPs (regression) as robustness check"),
    ("Statistics", "Cross-task classification transfer bias",
     "Cluster-based permutation tests across subjects: game events vs oddball rare/standard & win/loss"),
]
tx, ty, tw = 0.45, 2.02, 7.55
colw = [1.35, 3.05, 3.15]
tbl = s.shapes.add_table(len(rows), 3, Inches(tx), Inches(ty), Inches(tw), Inches(5.0)).table
for j, w in enumerate(colw): tbl.columns[j].width = Inches(w)
for i, r in enumerate(rows):
    tbl.rows[i].height = Inches(0.36 if i == 0 else 0.58)
    for j, val in enumerate(r):
        c = tbl.cell(i, j); c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.03)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid()
        if i == 0: c.fill.fore_color.rgb = SLATE if j < 2 else ORANGE
        elif j == 2: c.fill.fore_color.rgb = TINT
        else: c.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
        tf = c.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; run = p.add_run(); run.text = val
        f = run.font; f.name = FONT; f.size = Pt(11 if i == 0 else 10.5)
        f.bold = (i == 0 or j == 0); f.color.rgb = WHITE if i == 0 else NAVY
text(tx, 7.08, tw, 0.25, [("Authors' column read from their released scripts (ds003517/code); to be cross-checked against the paper's Methods.",
                           {"size": 9, "color": GREY, "italic": True})])

# ---------- figure + first impressions ----------
fx, fw = 8.25, 4.63
pic = s.shapes.add_picture(str(HERE / "sub-001_continuous_events_slide.png"), Inches(fx), Inches(2.02), width=Inches(fw))
fh = pic.height / 914400
y = 2.02 + fh + 0.08
text(fx, y, fw, 0.3, [("First look", {"bold": True, "size": 13})])
bul = [
    "Run 1: oddball (159 std / 41 rare) + gambling (18 win / 17 loss); run 2: 46 min of play",
    "~2 events/s and repeated wall hits → strongly overlapping ERPs",
    "Blinks at Fp1/Fp2, 60 Hz line noise; BIDS labels for S98–S100 contradict the authors' code → use trigger codes",
]
paras = [[("•  " + b, {"size": 10.5, "color": NAVY, "after": 2})] for b in bul]
text(fx, y + 0.3, fw, 7.3 - (y + 0.34), paras)
s.shapes._spTree  # keep
prs.save(HERE / "M2_GamePlaying_ProcessingPipeline.pptx")
print("saved")
