"""Extra figures for M3 slide 2 (sub-001): raw vs processed overlay, butterfly plot.

Needs: derivatives/sub-001/sub-001_clean_raw.fif and sub-001_erp-ave.fif
Usage: python M3/plot_slide2_figs.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import config as C  # noqa: E402

mne.set_log_level("ERROR")
SUB = "001"
D = C.DERIV / f"sub-{SUB}"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# ---------------- raw vs processed (same 6 s, oddball block, with a blink) -------
raw = mne.io.read_raw_eeglab(f"{C.bids_base(SUB, C.RUNS['lab'])}_eeg.set", preload=True)
raw.set_channel_types({ch: "eog" for ch in C.EOG_CHANNELS})
clean = mne.io.read_raw_fif(D / f"sub-{SUB}_clean_raw.fif", preload=True)
blinks = mne.preprocessing.find_eog_events(raw, ch_name="VEOG")[:, 0] / raw.info["sfreq"]
blinks = blinks[(blinks > 100) & (blinks < raw.times[-1] - 10)]  # a blink inside the lab run
t0 = float(blinks[len(blinks) // 2]) - 2.0
win = 6.0
chans = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "Oz", "T7", "T8"]
r = raw.copy().crop(t0, t0 + win).get_data(picks=chans) * 1e6
c = clean.copy().crop(t0, t0 + win).get_data(picks=chans) * 1e6
tr = np.arange(r.shape[1]) / raw.info["sfreq"]
tc = np.arange(c.shape[1]) / clean.info["sfreq"]
fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=220)
sp = 80
for k, ch in enumerate(chans):
    ax.plot(tr, r[k] - r[k].mean() - k * sp, color="0.15", lw=0.6, label="unprocessed (raw)" if k == 0 else None)
    ax.plot(tc, c[k] - c[k].mean() - k * sp, color="#d62728", lw=0.9, label="processed" if k == 0 else None)
ax.set_yticks([-k * sp for k in range(len(chans))]); ax.set_yticklabels(chans)
ax.set_xlim(0, win); ax.set_xlabel(f"time (s) from {t0:.0f} s in the lab run")
ax.plot([win - 0.1] * 2, [sp * 0.6, sp * 0.6 - 50], color="k", lw=2); ax.text(win - 0.15, sp * 0.35, "50 µV", ha="right", fontsize=8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=9)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "m3_raw_vs_processed.png"); plt.close(fig)

# ---------------- butterfly: rare - standard -------------------------------------
ev = {e.comment: e for e in mne.read_evokeds(D / f"sub-{SUB}_erp-ave.fif")}
diff = mne.combine_evoked([ev["oddball/rare"], ev["oddball/standard"]], weights=[1, -1])
fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=220)
diff.plot(picks="eeg", gfp=True, spatial_colors=True, axes=ax, show=False, titles=dict(eeg=""))
for txt in list(ax.texts):
    if "ave" in txt.get_text():
        txt.remove()
ax.set_title(f"Butterfly: oddball rare − standard ({len(diff.ch_names)} ch, GFP shaded)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "m3_butterfly_p3.png"); plt.close(fig)
print("saved figures to", OUT)
