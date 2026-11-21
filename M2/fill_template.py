"""Fill the official M2 template (M2_NAME_NAME_NAME.pptx) for Team Beans."""
import copy
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
import os
TEMPLATE = Path(os.environ.get("M2_TEMPLATE", ROOT / "M2_NAME_NAME_NAME.pptx"))  # official ILIAS template
prs = Presentation(TEMPLATE)
s1, s2 = prs.slides[0], prs.slides[1]
by_id = lambda slide, i: next(sh for sh in slide.shapes if sh.shape_id == i)
def delete(sh): sh._element.getparent().remove(sh._element)

def set_para(p, text, size=None, bold=None):
    runs = p.runs
    for r in runs[1:]: r._r.getparent().remove(r._r)
    r = runs[0]; r.text = text
    if size: r.font.size = Pt(size)
    if bold is not None: r.font.bold = bold
    return r

# ================= SLIDE 1 =================
title = by_id(s1, 60).text_frame.paragraphs[0]
set_para(title, "Milestone 2: Team „Beans“")

mem = by_id(s1, 62).text_frame
for p, val in zip(mem.paragraphs, [" Bhavika Balapota, Jasdeep Singh, Manmeet Kholi",
                                   " Cavanagh & Castellanos (2016) · OpenNeuro ds003517"]):
    for r in p.runs[2:]: r._r.getparent().remove(r._r)
    p.runs[1].text = val; p.runs[1].font.bold = False
mem_sh = by_id(s1, 62); mem_sh.width = Inches(11.6)

rq = by_id(s1, 65)
set_para(rq.text_frame.paragraphs[0],
         "Do game events (crashes, missile hits) evoke the same EEG patterns as oddball targets and gambling wins?", size=17)

delete(by_id(s1, 61))   # template logo (strawberry); M1 had none
delete(by_id(s1, 68))   # "Add more rows!!" note
for i in (64,):  delete(by_id(s1, i))  # empty text box

# sticky note -> real doubt
st = by_id(s1, 69)
st.left, st.top, st.width, st.height = Inches(8.6), Inches(1.15), Inches(3.9), Inches(0.62)
st.text_frame.word_wrap = True
set_para(st.text_frame.paragraphs[0], "Note: authors’ code and paper disagree in places (e.g. baseline) → we follow the paper", size=13)

# ---- table ----
gf = next(sh for sh in s1.shapes if sh.has_table)
tbl = gf.table; tblx = tbl._tbl
pre = [
    ("Software", "MATLAB + EEGLAB 12 (FASTER plugin; lasso.m for decoding)", "Python: MNE-Python 1.8 (+ scikit-learn for decoding)"),
    ("Channels & ref.", "Drop EOG, TP9/10, FT9/10 → 60 ch; average ref (CPz recovered)", "All 63 ch + CPz; average ref; EOG kept for ICA"),
    ("Filter", "On epochs: 0.1 Hz high-pass (FFT) + 20 Hz low-pass", "On continuous data: 0.1–30 Hz zero-phase FIR"),
    ("60 Hz", "No separate step (20 Hz low-pass)", "Zapline (meegkit)"),
    ("Events", "Drop repeated wall/star hits < 500 ms; shift triggers 40 ms", "Same, plus flag events overlapping within ±500 ms"),
    ("Bad channels", "FASTER → interpolation (median 2 channels)", "PyPREP (RANSAC) + visual check → interpolation"),
    ("Artefacts", "ICA; blink/eye ICs by VEOG/HEOG correlation, checked by hand", "Picard ICA on 1 Hz copy; ICLabel (automatic)"),
    ("Epochs", "−2 to 2 s; bad epochs by FASTER", "−0.2 to 0.8 s; autoreject"),
    ("Baseline", "ERPs −200 to 0 ms; classifier −500 to −300 ms", "Baseline as regression covariate (no subtraction)"),
]
ana = [
    ("ERPs", "Mean ERP + wavelet power (0.1–20 Hz)", "P3 (Pz, 300–500 ms), RewP (FCz); overlap-corrected rERPs"),
    ("Decoding", "LASSO logistic reg., 48 ms windows → weights applied to game", "Time-resolved shrinkage LDA per sample → applied to game"),
    ("Statistic", "t-tests vs. random game “null epochs”, FDR", "Cluster permutation (ERPs); AUC vs. permutation null"),
]
trs = tblx.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}tr")
hdr, data_tpl, sep_tpl = trs[0], trs[1], trs[5]
for tr in trs[1:]: tblx.remove(tr)
def cell_set(tc, text, size, bold=None):
    p = tc.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}p")[0]
    from pptx.text.text import _Paragraph
    para = _Paragraph(p, None); r = set_para(para, text, size=size, bold=bold)
def add_row(tpl, vals, size=11, h=0.29):
    tr = copy.deepcopy(tpl); tr.set("h", str(int(Inches(h))))
    tcs = tr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}tc")
    for j, (tc, v) in enumerate(zip(tcs, vals)):
        cell_set(tc, v, size, bold=(j == 0))
        bp = tc.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}tcPr")
        for k in ("marT", "marB"): bp.set(k, "18000")
    tblx.append(tr)
hcs = hdr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}tc")
for tc, v in zip(hcs, ["Step", "Authors (paper Methods + scripts)", "Beans (MNE-Python)"]): cell_set(tc, v, 13, True)
for tc in hcs:
    bp = tc.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}tcPr")
    for k in ("marT", "marB"): bp.set(k, "18000")
hdr.set("h", str(int(Inches(0.32))))
for r in pre: add_row(data_tpl, r)
for r in ana: add_row(data_tpl, r)
colw = [1.75, 5.15, 5.15]
for gc, w in zip(tblx.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tblGrid"), colw): gc.set("w", str(int(Inches(w))))
TOP = 3.0
gf.left, gf.top, gf.width = Inches(0.65), Inches(TOP), Inches(sum(colw))
row_h = [0.32] + [0.29]*len(pre) + [0.29]*len(ana)
gf.height = Inches(sum(row_h))
ana_top = TOP + 0.32 + 0.29*len(pre)
# grey analysis box behind the analysis rows + label
box = by_id(s1, 59)
box.left, box.top, box.width = Inches(0.45), Inches(ana_top - 0.04), Inches(sum(colw) + 0.4)
box.height = Inches(0.29*len(ana) + 0.48)
lab = by_id(s1, 67)
lab.left, lab.top, lab.width, lab.height = Inches(0.65), Inches(ana_top + 0.29*len(ana) + 0.05), Inches(sum(colw)), Inches(0.36)
lab.text_frame.word_wrap = True
r = set_para(lab.text_frame.paragraphs[0], "Analysis: ", size=13, bold=True); r.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
r2 = lab.text_frame.paragraphs[0].add_run(); r2.text = "all 17 subjects downloaded & loaded in MNE; preprocessing not run yet (table = plan)"
r2.font.size = Pt(13); r2.font.name = "Calibri"; r2.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
# make sure box sits behind table
sp = s1.shapes._spTree; sp.remove(box._element); sp.insert(2, box._element)

# ================= SLIDE 2 =================
delete(by_id(s2, 70)); delete(by_id(s2, 72)); delete(by_id(s2, 78))
hd = by_id(s2, 71).text_frame
hd.paragraphs[1].runs[0].text = "sub-001, gameplay run: 10 s of continuous EEG with game events marked, and the raw power spectrum"
for r in hd.paragraphs[1].runs[1:]: r._r.getparent().remove(r._r)
by_id(s2, 71).width = Inches(12.3)
for i in (73, 75): delete(by_id(s2, i))
eeg = s2.shapes.add_picture(str(HERE / "figures/m2_slide2_continuous.png"), Inches(0.5), Inches(0.95), height=Inches(3.65))
psd = s2.shapes.add_picture(str(HERE / "figures/m2_slide2_psd.png"), Inches(7.85), Inches(1.15), width=Inches(5.0))
c1 = by_id(s2, 76); c1.left, c1.top, c1.width, c1.height = Inches(0.6), Inches(4.62), Inches(7.0), Inches(0.3)
c1.text_frame.word_wrap = True
set_para(c1.text_frame.paragraphs[0], "Many game events per second; repeated “crash wall” triggers (red); blinks at Fp1/Fp2", size=12)
c2 = by_id(s2, 77); c2.left, c2.top, c2.width, c2.height = Inches(7.95), Inches(4.3), Inches(5.0), Inches(0.3)
c2.text_frame.word_wrap = True
set_para(c2.text_frame.paragraphs[0], "Strong 60 Hz line noise (US mains) → needs removal", size=12)

db = by_id(s2, 74); db.left, db.top, db.width, db.height = Inches(0.5), Inches(5.0), Inches(12.4), Inches(2.4)
tf = db.text_frame; tf.word_wrap = True
doubts = [
    ("Lab tasks vs. game: ", "the classifier is trained on oddball/gambling data but tested on game data, which differ overall (authors did not normalise). How should we handle this?"),
    ("Overlapping responses: ", "~1.2 game events per second, so brain responses overlap. Use overlap-corrected (regression) ERPs instead of plain averages?"),
]
body = tf.paragraphs[1]
set_para(body, "x", size=14)
for _ in doubts[1:]:
    tf._txBody.append(copy.deepcopy(body._p))
for i, (p, (lead, rest)) in enumerate(zip(tf.paragraphs[1:], doubts), 1):
    r = set_para(p, f"{i}. {lead}", size=14, bold=True)
    r2 = p.add_run(); r2.text = rest
    r2.font.size = Pt(14); r2.font.bold = False; r2.font.name = r.font.name
    if r.font.color and r.font.color.type is not None: r2.font.color.rgb = r.font.color.rgb
    p.space_before = Pt(5)

cp = prs.core_properties; cp.title = "Milestone 2: Team „Beans“"; cp.author = "Bhavika Balapota, Jasdeep Singh, Manmeet Kholi"; cp.last_modified_by = "Team Beans"
out = ROOT / "M2_Balapota_Singh_Kholi.pptx"
prs.save(out); print("saved", out)
