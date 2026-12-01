"""Fill the official M3 template (M3_NAME_NAME_NAME.pptx from ILIAS) for Team Beans.

Numbers are read from the pipeline outputs, so the slides always match the code.
Needs (run first):
    python pipeline/01_preprocess.py --sub 001
    python pipeline/02_erp.py --sub 001
    python M3/plot_slide2_figs.py
    python pipeline/03_decoding.py --sub 001
    python M3/make_logo.py
Usage:  python M3/make_slide.py          (template path can be set with M3_TEMPLATE=...)
"""
import copy
import json
import os
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = HERE / "figures"
SUB = "001"
D = ROOT / "derivatives" / f"sub-{SUB}"
TEMPLATE = Path(os.environ.get("M3_TEMPLATE", ROOT / "M3_NAME_NAME_NAME.pptx"))

pre = json.loads((D / f"sub-{SUB}_preproc.json").read_text())
erp = json.loads((D / f"sub-{SUB}_erp.json").read_text())
for name, src in {"m3_psd_steps.png": "04_psd_steps.png", "m3_ica_components.png": "02_ica_components.png",
                  "m3_summary_erps.png": "08_summary_erps.png"}.items():
    shutil.copy(D / "figures" / src, FIGS / name)

prs = Presentation(TEMPLATE)
s1, s2 = prs.slides[0], prs.slides[1]
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def by_id(slide, i):
    return next(sh for sh in slide.shapes if sh.shape_id == i)


def delete(sh):
    sh._element.getparent().remove(sh._element)


def set_runs(p, segments, size=None):
    """Replace the runs of paragraph p, keeping the first run's formatting.

    segments: list of (text, style); style in {None, "b", "strike", "hl"}
    ("hl" = yellow highlight, the template's way to mark changes).
    """
    tpl = copy.deepcopy(p.runs[0]._r)
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    end = p._p.find(A + "endParaRPr")
    for text, style in segments:
        r = copy.deepcopy(tpl)
        rpr = r.find(A + "rPr")
        for tag in ("highlight",):
            for el in rpr.findall(A + tag):
                rpr.remove(el)
        rpr.set("strike", "sngStrike" if style == "strike" else "noStrike")
        rpr.set("b", "1" if style in ("b", "hl") else "0")
        if size:
            rpr.set("sz", str(int(size * 100)))
        if style == "strike":
            fill = rpr.find(A + "solidFill")
            if fill is not None:
                for ch in list(fill): fill.remove(ch)
                c = fill.makeelement(A + "srgbClr", {"val": "7F7F7F"}); fill.append(c)
        if style == "hl":
            hl = rpr.makeelement(A + "highlight", {})
            hl.append(hl.makeelement(A + "srgbClr", {"val": "FFFF38"}))
            # schema order: ... effectLst, highlight, uFillTx, latin ...
            anchor = rpr.find(A + "uFillTx")
            if anchor is None: anchor = rpr.find(A + "latin")
            if anchor is not None: anchor.addprevious(hl)
            else: rpr.append(hl)
        r.find(A + "t").text = text
        if end is not None: end.addprevious(r)
        else: p._p.append(r)


def add_logo(slide, old_id):
    delete(by_id(slide, old_id))
    pic = slide.shapes.add_picture(str(FIGS / "beans_logo.png"), Inches(11.35), Inches(0.08), height=Inches(1.25))
    pic.name = "Beans logo"
    return pic


# ============================== SLIDE 1 ==================================
set_runs(by_id(s1, 59).text_frame.paragraphs[0], [("Milestone 3: Team „Beans“", None)])
add_logo(s1, 60)

mem = by_id(s1, 61)
mem.width = Inches(10.2)
p = mem.text_frame.paragraphs[0]
set_runs(p, [("Members:", "b"), (" Bhavika Balapota, Jasdeep Singh, Manmeet Kohli", None)])
tf = mem.text_frame
for extra in tf.paragraphs[1:]:
    extra._p.getparent().remove(extra._p)
tf._txBody.append(copy.deepcopy(p._p))
set_runs(tf.paragraphs[1], [("Dataset:", "b"), (" Cavanagh & Castellanos (2016), OpenNeuro ds003517 (17 subjects)", None)])

rq_h = by_id(s1, 62); rq_h.top = Inches(1.72)
rq = by_id(s1, 64); rq.top = Inches(2.05)
set_runs(rq.text_frame.paragraphs[0],
         [("Do game events (crashes, missile hits) evoke the same EEG patterns as oddball targets and gambling wins?", None)], 17)
pl_h = by_id(s1, 68); pl_h.top = Inches(2.5)
delete(by_id(s1, 66))  # "Analysis: fill in ..." instruction -> separator row in the table instead
delete(by_id(s1, 63))  # empty text box

ica = pre["ica"]
n_by = {}
for e in ica["excluded"]:
    n_by[e["label"].split()[0]] = n_by.get(e["label"].split()[0], 0) + 1
ic_txt = ", ".join(f"{v} {k}" for k, v in sorted(n_by.items(), key=lambda kv: -kv[1]))
rj = {k: erp[f"rejection_{k}"]["pct_dropped"] for k in ("oddball", "gamble", "game")}

dec_f = D / f"sub-{SUB}_decoding.json"
if dec_f.exists():
    dec = json.loads(dec_f.read_text())
    tr = dec["transfer"]
    dec_row = [("time-resolved LDA → game", None),
               (f"; oddball AUC ≤ {dec['oddball_within']['peak_auc']:.2f}, controls (stars) transfer too → M4", "hl")]
else:
    dec_row = [("time-resolved LDA → game", None), (" not run yet (M4)", "hl")]

rows = [  # (step, authors, [(text, style)])  style: None / "strike" (M2 plan) / "hl" (new since M2)
    ("Software", "MATLAB, EEGLAB 12, FASTER", [("MNE-Python 1.8, meegkit, PyPREP, ICLabel, scikit-learn", None)]),
    ("Line noise", "none (20 Hz low-pass)", [("Zapline 60 Hz", None), (" 6 components, before filtering", "hl")]),
    ("Filter", "0.1–20 Hz on 4 s epochs", [("0.1–30 Hz zero-phase FIR on continuous data", None)]),
    ("Bad channels", "FASTER → interpolate", [("PyPREP RANSAC", None), (" per run", "hl"), (" → interpolate", None),
                                              (f" ({', '.join(pre['bad_channels']) or 'none'})", "hl")]),
    ("Reference", "average, 60 ch", [("average, all 63 ch + CPz recovered", None)]),
    ("Artefacts", "ICA; eye ICs by EOG correlation", [("Picard ICA on 1 Hz copy + ICLabel", None),
                                                    (f" (p>.8: eye, heart, muscle, noise)", "hl")]),
    ("Events", "1st wall/star per 500 ms; +40 ms", [("same + overlapping events flagged", None)]),
    ("Epochs", "−2…2 s; FASTER", [("−0.2…0.8 s; ", None), ("autoreject", "strike"), (f" 150 µV p-p ({rj['oddball']:.0f}% oddball dropped)", "hl")]),
    ("Baseline", "subtract −200…0 ms", [("regression covariate", None), ("; game rERPs: −200…0 ms", "hl")]),
    ("Analysis", "", []),
    ("ERPs", "mean ERP + wavelet power", [("P3 (Pz), RewP (FCz); game: overlap-corrected rERPs", None)]),
    ("Decoding", "LASSO, 48 ms windows → game", dec_row),
    ("Statistic", "t-tests vs. null epochs, FDR", [("cluster permutation", None), ("; 1 subject: across trials", "hl")]),
]
gf = next(sh for sh in s1.shapes if sh.has_table)
tblx = gf.table._tbl
trs = tblx.findall(A + "tr")
hdr, tpl_row, sep_row = trs[0], trs[1], trs[5]
for tr in trs[1:]:
    tblx.remove(tr)
from pptx.text.text import _Paragraph  # noqa: E402

FONT, ROW_H, HDR_H = 12, 0.29, 0.31


def fill(tc, segments, size=FONT):
    ps = tc.findall(".//" + A + "p")
    for extra in ps[1:]: extra.getparent().remove(extra)
    set_runs(_Paragraph(ps[0], None), segments or [("", None)], size)
    endp = ps[0].find(A + "endParaRPr")
    if endp is not None:
        endp.set("sz", str(int(size * 100)))
    pr = tc.find(A + "tcPr")
    for k in ("marT", "marB"): pr.set(k, "18000")
    for k in ("marL", "marR"): pr.set(k, "54000")


for tc, v in zip(hdr.findall(A + "tc"), ["Step", "Authors (paper)", "Beans (yellow + bold = changed since M2; struck = old M2 plan)"]):
    fill(tc, [(v, "b")], 13)
hdr.set("h", str(int(Inches(HDR_H))))
for step, auth, ours in rows:
    sep = step == "Analysis"
    tr = copy.deepcopy(sep_row if sep else tpl_row)
    tr.set("h", str(int(Inches(ROW_H))))
    tcs = tr.findall(A + "tc")
    fill(tcs[0], [("Analysis ↓" if sep else step, "b")])
    fill(tcs[1], [(auth, None)] if auth else [])
    fill(tcs[2], ours)
    if sep:
        for tc in tcs:
            pr = tc.find(A + "tcPr")
            for f in pr.findall(A + "solidFill"): pr.remove(f)
            sf = pr.makeelement(A + "solidFill", {}); sf.append(sf.makeelement(A + "srgbClr", {"val": "E7E6E6"}))
            pr.append(sf)
    tblx.append(tr)
colw = [1.55, 3.95, 6.6]
for gc, w in zip(tblx.find(A + "tblGrid"), colw):
    gc.set("w", str(int(Inches(w))))
gf.left, gf.top, gf.width = Inches(0.62), Inches(2.95), Inches(sum(colw))
gf.height = Inches(HDR_H + ROW_H * len(rows))

# sticky notes: yellow = legend, orange = what we are unsure about
delete(by_id(s1, 67))  # header already says "yellow = changed since M2"
og = by_id(s1, 69)
og.left, og.top, og.width, og.height = Inches(9.25), Inches(1.33), Inches(3.95), Inches(0.62)
og.rotation = 4
og.text_frame.word_wrap = True
n_mus = n_by.get("muscle", 0)
set_runs(og.text_frame.paragraphs[0],
         [(f"Unsure: ICLabel flags {n_mus} of {ica['n_components']} ICs as muscle. Remove all, or only eye + heart?", None)], 13)

# ============================== SLIDES 2 + 3 ================================
# Slide 2 = preprocessing sanity checks, slide 3 = ERP + decoding results
# (one crowded slide was split for readability). Slide 3 reuses the template's
# heading and green notes: they are copied from slide 2 before anything is deleted.
s3 = prs.slides.add_slide(s2.slide_layout)
for ph in list(s3.placeholders):
    delete(ph)
for i in (70, 81, 85, 73):  # heading + 3 notes (text only, no image relations)
    s3.shapes._spTree.append(copy.deepcopy(by_id(s2, i)._element))


def heading(slide, title, bold, rest):
    hd = by_id(slide, 70)
    hd.width = Inches(10.6)
    tf = hd.text_frame
    set_runs(tf.paragraphs[0], [(title, None)])
    set_runs(tf.paragraphs[1], [(bold, "b"), (rest, None)], 14)
    for extra in tf.paragraphs[2:]:
        extra._p.getparent().remove(extra._p)


add_logo(s2, 83)
s3.shapes.add_picture(str(FIGS / "beans_logo.png"), Inches(11.35), Inches(0.08), height=Inches(1.25)).name = "Beans logo"
heading(s2, "3. One-Subject-Results (sub-001): preprocessing",
        "Whole pipeline runs end-to-end (01_preprocess → 02_erp → 03_decoding). ",
        "All plots are the sanity figures our scripts write automatically.")
heading(s3, "3. One-Subject-Results (sub-001): ERPs & decoding",
        "Lab ERPs, overlap-corrected game ERPs and oddball → game decoding. ",
        "Same 150 µV epoch rejection everywhere.")

for i in (71, 72, 74, 76, 77, 80, 82, 73, 84, 81, 85):
    delete(by_id(s2, i))


def pic(slide, name, left, top, width=None, height=None, src=FIGS):
    kw = {"width": Inches(width)} if width else {"height": Inches(height)}
    return slide.shapes.add_picture(str(src / name), Inches(left), Inches(top), **kw)


def note(slide, shape_id, text, left, top, width, rot, size=12):
    sh = by_id(slide, shape_id)
    sh.left, sh.top, sh.width, sh.height = Inches(left), Inches(top), Inches(width), Inches(0.36)
    sh.rotation = rot
    sh.text_frame.word_wrap = True
    for extra in sh.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    set_runs(sh.text_frame.paragraphs[0], [(text, None)], size)
    # move note to the front (above pictures)
    sp = sh._element; tree = sp.getparent(); tree.remove(sp); tree.append(sp)


# ---------------- slide 2: preprocessing (3 figures in one row, same height) ----
H2 = 2.9
pic(s2, "m3_raw_vs_processed.png", 0.2, 1.25, height=H2)
pic(s2, "m3_psd_steps.png", 5.3, 1.25, height=H2)
pic(s2, "m3_ica_components.png", 10.45, 1.42, height=H2 - 0.2)

lp = pre["line_noise_peak_dB"]
bl = pre["blink_amplitude_uV"]
eye = [e["ic"] for e in ica["excluded"] if e["label"] == "eye blink"]
heart = [e["ic"] for e in ica["excluded"] if e["label"] == "heart beat"]
note(s2, 78, f"Raw vs. processed: blinks {bl['before']:.0f} → {bl['after']:.0f} µV, drift gone", 0.45, 4.35, 4.5, -2)
note(s2, 79, f"Filter check: 60 Hz peak {lp['before_max']:.0f} → {lp['after_max']:.1f} dB (worst channel)", 5.4, 4.35, 4.6, 2)
kinds = [(eye, "eye"), (heart, "heart"), ([e["ic"] for e in ica["excluded"] if e["label"] == "channel noise"], "noise")]
ic_note = "; ".join(f"IC{', IC'.join(map(str, ics))} {name}" for ics, name in kinds if ics)
note(s2, 75, f"ICA ({ica['n_components']} ICs, red = removed): {ic_note}; +{n_by.get('muscle', 0)} muscle",
     10.2, 4.25, 3.0, -2, 11)

# scripts overview (template asks for it): one line per script
box = s2.shapes.add_textbox(Inches(0.6), Inches(5.05), Inches(12.2), Inches(2.0))
box.name = "Scripts overview"
tf = box.text_frame; tf.word_wrap = True
scripts = [("pipeline/config.py", "every parameter + a Decision/Rationale comment"),
           ("pipeline/01_preprocess.py", "Zapline 60 Hz → 0.1 Hz high-pass → PyPREP per run → interpolate → avg. ref → Picard ICA + ICLabel → 0.1–30 Hz"),
           ("pipeline/02_erp.py", "events (+40 ms, dedup, overlap flags) → 150 µV rejection → ERPs, baseline regression, rERPs, cluster test"),
           ("pipeline/03_decoding.py", "time-resolved LDA (scaler fitted in train folds), permutation null, transfer to game events"),
           ("pipeline/checks/", "Zapline ablation, rERP simulation, autoreject stability  ·  M3/make_slide.py: these slides, numbers read from JSON")]


def run(pp, text, bold=False, mono=False, size=13):
    r = pp.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold
    r.font.name = "Courier New" if mono else "Calibri"
    r.font.color.rgb = RGBColor(0x26, 0x26, 0x26)


run(tf.paragraphs[0], "Scripts (run in this order, each writes a JSON report + figures):", bold=True, size=14)
for path, what in scripts:
    pp = tf.add_paragraph(); pp.space_before = Pt(3)
    run(pp, path, mono=True); run(pp, "  " + what)

# ---------------- slide 3: ERPs + decoding -------------------------------------
pic(s3, "m3_butterfly_p3.png", 0.2, 1.2, height=2.75)
pic(s3, "m3_summary_erps.png", 4.75, 1.3, width=8.45)
pic(s3, "09_decoding.png", 0.2, 4.55, width=8.9, src=D / "figures")
note(s3, 81, "Confusing: no clean P3 peak, difference grows until 0.8 s (left-lateral −, right-posterior +). Artefact or slow wave?",
     0.3, 4.0, 4.3, 1, 10.5)
ce = erp["game_P3_300_500ms_uV_Pz"]["game/crash_enemy"]
note(s3, 85, f"Feedback? Game 'P3' at Pz (crash enemy): {ce['plain_average']:+.1f} µV average → {ce['rERP']:+.1f} µV overlap-corrected",
     5.1, 3.45, 7.9, -1, 12)
if dec_f.exists():
    ow = dec["oddball_within"]
    t = {k.split("/")[1]: v["train"]["auc_300_500ms"] for k, v in dec["transfer"].items()}
    dec_note = (f"Decoding: rare vs. standard AUC {ow['peak_auc']:.2f} at {ow['peak_time_s'] * 1000:.0f} ms "
                f"(chance threshold {ow['perm_threshold_auc_max_stat']:.2f}). Transfer, 300–500 ms: crash enemy "
                f"{t['crash_enemy']:.2f}, but ammo {t['ammo']:.2f} / star {t['star']:.2f} too → "
                f"'rare-like' or just 'something happened'?")
else:
    dec_note = "Decoding: not run yet (03_decoding.py)"
note(s3, 73, dec_note, 9.35, 4.85, 3.8, 2, 12)
by_id(s3, 73).height = Inches(1.3)

cp = prs.core_properties
cp.title = "Milestone 3: Team „Beans“"; cp.author = "Bhavika Balapota, Jasdeep Singh, Manmeet Kohli"
cp.last_modified_by = "Team Beans"
out = ROOT / "M3_Balapota_Singh_Kohli.pptx"
prs.save(out)
print("saved", out)
