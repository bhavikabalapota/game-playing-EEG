"""Figures sized for the M2 template, slide 2 ('3. Data')."""
import mne, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
mne.set_log_level("ERROR")
ROOT = Path(__file__).resolve().parents[1] / "ds003517"; OUT = Path(__file__).resolve().parent / "figures"
base = ROOT / "sub-001/eeg/sub-001_task-ContinuousVideoGamePlay_run-02"
raw = mne.io.read_raw_eeglab(f"{base}_eeg.set", preload=True)
raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
disp = raw.copy().filter(0.5, 40, picks="all")
ev = pd.read_csv(f"{base}_events.tsv", sep="\t")
EVT = {"S 93": ("Collect star", "#2ca02c"), "S 94": ("Collect ammo", "#8c564b"), "S 97": ("Missile hit enemy", "#ff7f0e"),
       "S 91": ("Crash wall", "#d62728"), "S 92": ("Crash enemy", "#9467bd"), "S 90": ("Shoot button", "#7f7f7f")}
t0, win = 309.0, 10.0
chans = ["Fp1","Fp2","Fz","FCz","Cz","Pz","P3","P4","O1","Oz","O2","VEOG","HEOG"]
i0, i1 = raw.time_as_index([t0, t0 + win])
data = disp.get_data(picks=chans, start=i0, stop=i1) * 1e6
t = np.arange(data.shape[1]) / raw.info["sfreq"] + t0
sub = ev[ev.value.isin(EVT) & (ev.onset >= t0) & (ev.onset < t0 + win)]

# --- Fig A: continuous EEG with events (wide) ---
fig = plt.figure(figsize=(8.0, 4.6), dpi=250)
ax = fig.add_axes([0.08, 0.11, 0.70, 0.86])
sp = 55
for k, (c, y) in enumerate(zip(chans, data)):
    if "EOG" in c: y = (y - np.median(y)) / (np.percentile(np.abs(y - np.median(y)), 99) + 1e-12) * sp * 0.8
    ax.plot(t, np.clip(y, -1.4*sp, 1.4*sp) - k*sp, lw=0.6, color="#555555" if "EOG" in c else "#1f4e79")
ax.set_yticks([-k*sp for k in range(len(chans))]); ax.set_yticklabels([c + ("*" if "EOG" in c else "") for c in chans], fontsize=10)
seen = set()
for _, r in sub.iterrows():
    lab, colr = EVT[r.value]
    ax.axvline(r.onset, color=colr, lw=1.3, alpha=0.9, ls="--" if r.value == "S 90" else "-", label=None if lab in seen else lab); seen.add(lab)
ax.set_xlim(t0, t0+win); ax.set_ylim(-(len(chans)-0.3)*sp, 0.9*sp); ax.tick_params(axis="x", labelsize=10)
ax.set_xlabel("Time in gameplay run (s)", fontsize=10)
ax.plot([t0+win-0.15]*2, [0.75*sp, 0.75*sp-50], color="k", lw=2, clip_on=False); ax.text(t0+win-0.25, 0.45*sp, "50 µV", ha="right", fontsize=9)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
order = ["Collect star","Collect ammo","Missile hit enemy","Crash wall","Crash enemy","Shoot button"]
h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h))
ax.legend([d[o] for o in order if o in d], [o for o in order if o in d], loc="upper left", bbox_to_anchor=(1.01, 1.0),
          fontsize=10, frameon=False, title="Game events", title_fontsize=10)
fig.text(0.80, 0.30, "sub-001, run 2 (game)\n0.5–40 Hz for display\n*EOG rescaled", fontsize=9, color="#555555", va="top")
fig.savefig(OUT / "m2_slide2_continuous.png", bbox_inches="tight", pad_inches=0.05)

# --- Fig B: PSD (raw) ---
psd = raw.compute_psd(picks="eeg", fmin=1, fmax=100, tmin=60, tmax=660, n_fft=2048)
f = psd.freqs; p = 10*np.log10(psd.get_data() * 1e12)
fig, ax = plt.subplots(figsize=(4.6, 2.9), dpi=250)
ax.plot(f, p.T, color="#1f4e79", lw=0.4, alpha=0.25); ax.plot(f, np.median(p, 0), color="k", lw=1.4, label="median of 63 channels")
ax.annotate("60 Hz line noise", xy=(60, np.median(p,0)[np.argmin(abs(f-60))] + 8), xytext=(66, 8), fontsize=9, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1))
ax.annotate("alpha ~10 Hz", xy=(10, np.median(p,0)[np.argmin(abs(f-10))]), xytext=(18, 12), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("Frequency (Hz)", fontsize=10); ax.set_ylabel("Power (dB µV²/Hz)", fontsize=10); ax.tick_params(labelsize=9)
ax.set_title("sub-001 power spectrum (unfiltered)", fontsize=10, loc="left")
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "m2_slide2_psd.png")
print("done")
