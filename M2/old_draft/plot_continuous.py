"""M2: first impression of continuous EEG (sub-001, gameplay run) with events marked."""
import mne, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
mne.set_log_level("ERROR")
ROOT = Path(__file__).resolve().parents[2] / "ds003517"
OUT = Path(__file__).resolve().parent
base = ROOT / "sub-001/eeg/sub-001_task-ContinuousVideoGamePlay_run-02"

raw = mne.io.read_raw_eeglab(f"{base}_eeg.set", preload=True)
raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
ev = pd.read_csv(f"{base}_events.tsv", sep="\t")

# Display-only filtering (raw has large DC offsets); NOT part of the analysis pipeline
disp = raw.copy().filter(0.5, 40, picks="all")

EVT = {  # code -> (label, colour) ; codes from authors' ExAAx header
    "S 91": ("Crash wall", "#d62728"),
    "S 92": ("Crash enemy", "#9467bd"),
    "S 93": ("Collect star", "#2ca02c"),
    "S 94": ("Collect ammo", "#8c564b"),
    "S 97": ("Missile hit enemy", "#ff7f0e"),
    "S 90": ("Shoot button", "#7f7f7f"),
}
ev = ev[ev.value.isin(EVT)]

# choose the 10-s window containing the most distinct event types (after 60 s of play)
win = 10.0
best, t0 = -1, 60.0
for s in np.arange(60, raw.times[-1] - win, 1.0):
    sub = ev[(ev.onset >= s) & (ev.onset < s + win)]
    score = sub.value.nunique() * 100 + len(sub)
    if sub.value.nunique() == len(EVT) and score > best:
        best, t0 = score, s
if best < 0:
    for s in np.arange(60, raw.times[-1] - win, 1.0):
        sub = ev[(ev.onset >= s) & (ev.onset < s + win)]
        score = sub.value.nunique() * 100 + len(sub)
        if score > best: best, t0 = score, s
print("window start", t0)

chans = ["Fp1","Fp2","F3","Fz","F4","FCz","C3","Cz","C4","CP1","CP2","P3","Pz","P4","O1","Oz","O2","VEOG","HEOG"]
chans = [c for c in chans if c in raw.ch_names]
i0, i1 = raw.time_as_index([t0, t0 + win])
data = disp.get_data(picks=chans, start=i0, stop=i1) * 1e6
t = np.arange(data.shape[1]) / raw.info["sfreq"] + t0

fig = plt.figure(figsize=(11, 6.2), dpi=200)
ax = fig.add_axes([0.07, 0.10, 0.70, 0.80])
spacing = 60
for k, (c, y) in enumerate(zip(chans, data)):
    off = -k * spacing
    col = "#1f4e79" if c not in ("VEOG", "HEOG") else "#555555"
    if c in ("VEOG", "HEOG"):  # bipolar EOG has much larger amplitude: scale to its own robust range
        y = y - np.median(y); y = y / (np.percentile(np.abs(y), 99) + 1e-12) * spacing * 0.8
    ax.plot(t, np.clip(y, -1.4*spacing, 1.4*spacing) + off, lw=0.55, color=col)
ax.set_yticks([-k * spacing for k in range(len(chans))]); ax.set_yticklabels([c + (" *" if "EOG" in c else "") for c in chans], fontsize=8)
sub = ev[(ev.onset >= t0) & (ev.onset < t0 + win)]
seen = set()
for _, r in sub.iterrows():
    lab, colr = EVT[r.value]
    ax.axvline(r.onset, color=colr, lw=1.1, alpha=0.85, ls="--" if r.value == "S 90" else "-",
               label=lab if lab not in seen else None)
    seen.add(lab)
ax.set_xlim(t0, t0 + win); ax.set_ylim(-(len(chans) - 0.3) * spacing, 1.2 * spacing)
ax.set_xlabel("Time (s) in gameplay run      * EOG rescaled (own amplitude range)", fontsize=9)
ax.plot([t0 + win - 0.6]*2, [0.6*spacing, 0.6*spacing - 50], color="k", lw=2, clip_on=False)
ax.text(t0 + win - 0.65, 0.35*spacing, "50 µV", ha="right", fontsize=7)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title(f"sub-001 · gameplay run · {win:.0f} s of continuous EEG (0.5–40 Hz for display)", fontsize=10, loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, title="Events", title_fontsize=8)

# PSD inset: shows 60 Hz line noise & overall spectrum (raw, unfiltered)
ax2 = fig.add_axes([0.81, 0.12, 0.17, 0.30])
psd = raw.compute_psd(picks="eeg", fmin=1, fmax=100, tmin=60, tmax=660, n_fft=2048)
f = psd.freqs; p = 10*np.log10(psd.get_data() * 1e12)
ax2.plot(f, p.T, color="#1f4e79", lw=0.3, alpha=0.3); ax2.plot(f, np.median(p, 0), color="k", lw=1)
ax2.axvline(60, color="#d62728", lw=0.8, ls=":")
ax2.text(62, np.median(p,0).max(), "60 Hz", color="#d62728", fontsize=7, va="top")
ax2.set_xlabel("Hz", fontsize=7); ax2.set_ylabel("dB µV²/Hz", fontsize=7); ax2.tick_params(labelsize=6)
ax2.set_title("PSD (raw, all chans)", fontsize=7)
fig.savefig(OUT / "sub-001_continuous_events.png", bbox_inches="tight")

# counts per event for the slide
full = pd.read_csv(f"{base}_events.tsv", sep="\t")
print(full.value.value_counts().to_dict())
bads_flat = [c for c in raw.copy().pick("eeg").ch_names if np.std(raw.get_data(picks=c)) < 1e-7]
print("flat chans", bads_flat)

# ---------- compact, slide-legible version ----------
chans2 = ["Fp1","Fp2","Fz","FCz","Cz","CP1","Pz","P3","P4","O1","Oz","O2","VEOG","HEOG"]
data2 = disp.get_data(picks=chans2, start=i0, stop=i1) * 1e6
fig = plt.figure(figsize=(6.6, 5.0), dpi=250)
ax = fig.add_axes([0.11, 0.10, 0.87, 0.755])
sp = 55
for k, (c, y) in enumerate(zip(chans2, data2)):
    if "EOG" in c:
        y = y - np.median(y); y = y / (np.percentile(np.abs(y), 99) + 1e-12) * sp * 0.8
    ax.plot(t, np.clip(y, -1.4*sp, 1.4*sp) - k*sp, lw=0.6, color="#555555" if "EOG" in c else "#1f4e79")
ax.set_yticks([-k*sp for k in range(len(chans2))])
ax.set_yticklabels([c + ("*" if "EOG" in c else "") for c in chans2], fontsize=9)
seen = set()
for _, r in sub.iterrows():
    lab, colr = EVT[r.value]
    ax.axvline(r.onset, color=colr, lw=1.3, alpha=0.9, ls="--" if r.value == "S 90" else "-", label=lab if lab not in seen else None)
    seen.add(lab)
ax.set_xlim(t0, t0+win); ax.set_ylim(-(len(chans2)-0.3)*sp, 0.9*sp)
ax.tick_params(axis="x", labelsize=9)
ax.set_xlabel("Time in gameplay run (s)   ·   0.5–40 Hz for display   ·   *EOG rescaled", fontsize=9)
ax.plot([t0+win-0.15]*2, [0.75*sp, 0.75*sp-50], color="k", lw=2, clip_on=False)
ax.text(t0+win-0.25, 0.5*sp, "50 µV", ha="right", fontsize=8)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
order = ["Collect star","Collect ammo","Missile hit enemy","Crash wall","Crash enemy","Shoot button"]
h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h))
ax.legend([d[o] for o in order if o in d], [o for o in order if o in d], loc="lower left", bbox_to_anchor=(-0.02, 1.0),
          ncol=3, fontsize=9, frameon=False, handlelength=1.6, columnspacing=1.2)
fig.text(0.11, 0.965, f"sub-001 · continuous EEG with game events ({t0:.0f}–{t0+win:.0f} s)", fontsize=11, weight="bold")
fig.savefig(OUT / "sub-001_continuous_events_slide.png")
