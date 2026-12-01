"""Step 1: continuous preprocessing for one subject.

Order (each step is explained in config.py):
    load both runs -> Zapline (60 Hz) -> high-pass 0.1 Hz -> concatenate
    -> PyPREP bad channels -> interpolate -> add CPz + average reference
    -> ICA (fitted on 1 Hz copy) + ICLabel -> low-pass 30 Hz -> resample 250 Hz

Usage:  python pipeline/01_preprocess.py --sub 001
Output: derivatives/sub-XXX/sub-XXX_clean_raw.fif, *_ica.fif, *_preproc.json,
        sanity figures in derivatives/sub-XXX/figures/
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from meegkit.dss import dss_line
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels

import config as C

mne.set_log_level("WARNING")


def load_run(sub: str, run: str) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_eeglab(f"{C.bids_base(sub, run)}_eeg.set", preload=True)
    raw.set_channel_types({ch: "eog" for ch in C.EOG_CHANNELS})
    raw.set_montage(C.MONTAGE)
    assert raw.info["sfreq"] == 500, "dataset is documented as 500 Hz"
    assert len(mne.pick_types(raw.info, eeg=True)) == 63, "expected 63 scalp channels"
    return raw


def zapline(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Remove 60 Hz with DSS/Zapline (de Cheveigné 2020) on EEG + EOG channels."""
    picks = mne.pick_types(raw.info, eeg=True, eog=True)
    x = raw.get_data(picks=picks).T  # (n_samples, n_channels)
    y, _ = dss_line(x, fline=C.LINE_FREQ, sfreq=raw.info["sfreq"], nremove=C.ZAPLINE_NREMOVE)
    raw._data[picks] = y.T
    return raw


def median_psd(raw, fmax=100):
    """Return freqs, median-over-channels dB, per-channel dB."""
    psd = raw.compute_psd(picks="eeg", fmin=0.5, fmax=fmax, n_fft=2048, reject_by_annotation=True)
    db = 10 * np.log10(psd.get_data() * 1e12)
    return psd.freqs, np.median(db, axis=0), db


def main(sub: str):
    out = C.deriv_dir(sub)
    report = {"subject": sub}

    # ---------------- load, Zapline, high-pass (per run) --------------------
    raws, psd_steps = [], {}
    for name, run in C.RUNS.items():
        raw = load_run(sub, run)
        if name == "game":
            psd_steps["1 raw (unfiltered)"] = median_psd(raw)
        raw = zapline(raw)
        if name == "game":
            psd_steps["2 after Zapline"] = median_psd(raw)
        raw.filter(C.HPASS, None, picks=["eeg", "eog"])

        # ------------ bad channels: PyPREP, PER RUN ------------------------
        # Decision/Rationale: detect per run and take the union. On the
        # concatenated data (game run = 47 of 61 min) PyPREP missed FT9/FT10,
        # which are clearly bad in the lab run alone (pipeline/checks/check_zapline.py).
        nc = NoisyChannels(raw.copy().pick("eeg"), random_state=C.PREP_SEED)
        nc.find_all_bads(ransac=C.PREP_RANSAC)
        report.setdefault("bad_channels_per_run", {})[name] = sorted(nc.get_bads())
        report.setdefault("bad_channels_by_type", {})[name] = {k: v for k, v in nc.get_bads(as_dict=True).items() if v}
        raws.append(raw)
    raw = mne.concatenate_raws(raws)  # adds BAD/EDGE boundary annotations
    report["duration_s"] = round(raw.times[-1], 1)
    bads = sorted(set().union(*report["bad_channels_per_run"].values()))
    report["bad_channels"] = bads
    assert len(bads) / 63 <= C.MAX_BAD_FRACTION, f"too many bad channels: {bads}"
    print(f"[sub-{sub}] bad channels: {bads}")

    raw.info["bads"] = bads
    fig = raw.plot_sensors(show_names=True, show=False, ch_type="eeg")
    fig.suptitle(f"sub-{sub}: bad channels (red) = {', '.join(bads) or 'none'}")
    fig.savefig(out / "figures" / "01_bad_channels.png", dpi=120)
    plt.close(fig)

    # ---------------- interpolate, re-create CPz, average reference --------
    raw.interpolate_bads(reset_bads=True)
    raw = mne.add_reference_channels(raw, C.ONLINE_REF)
    raw.set_montage(C.MONTAGE)
    raw.set_eeg_reference("average", projection=False)
    assert C.ONLINE_REF in raw.ch_names
    eeg = raw.get_data(picks="eeg")
    assert np.allclose(eeg.mean(axis=0), 0, atol=1e-9), "average reference failed"

    # ---------------- ICA on a 1 Hz high-passed copy ------------------------
    raw_ica = raw.copy().filter(C.ICA_HPASS, None, picks=["eeg", "eog"]).resample(C.SFREQ_OUT)
    # Decision/Rationale: estimate the rank from the DATA. Average reference (and
    # any interpolation) removes dimensions; rank="info" does not see a
    # non-projector average reference, and fitting more ICs than the rank gives
    # spurious single-electrode components.
    rank = mne.compute_rank(raw_ica, rank=None)["eeg"]
    assert rank <= len(mne.pick_types(raw_ica.info, eeg=True)) - 1 - len(bads), f"rank {rank} too high"
    report["data_rank"] = int(rank)
    ica = mne.preprocessing.ICA(n_components=rank, method=C.ICA_METHOD,
                                fit_params=C.ICA_FIT_PARAMS, random_state=C.ICA_SEED, max_iter="auto")
    ica.fit(raw_ica, picks="eeg", reject_by_annotation=True)
    ic = label_components(raw_ica, ica, method="iclabel")
    labels, proba = ic["labels"], ic["y_pred_proba"]
    exclude = [i for i, (lab, p) in enumerate(zip(labels, proba))
               if lab in C.ICLABEL_REJECT and p > C.ICLABEL_THRESH]
    # Cross-check with the authors' criterion (correlation with VEOG/HEOG)
    eog_idx, eog_scores = ica.find_bads_eog(raw_ica, ch_name=C.EOG_CHANNELS)
    ica.exclude = exclude
    report["ica"] = {
        "n_components": int(ica.n_components_),
        "excluded": [{"ic": i, "label": labels[i], "p": round(float(proba[i]), 2)} for i in exclude],
        "eog_correlation_ics": [int(i) for i in eog_idx],
        "eog_ics_also_excluded_by_iclabel": sorted(set(eog_idx) & set(exclude)),
    }
    missing = set(eog_idx) - set(exclude)
    if missing:
        print(f"[sub-{sub}] WARNING: EOG-correlated ICs not excluded by ICLabel: {sorted(missing)}")
    print(f"[sub-{sub}] ICA excluded: {report['ica']['excluded']}")

    # Sanity plot: first 20 components with ICLabel label + probability
    figs = ica.plot_components(picks=range(min(20, ica.n_components_)), show=False)
    figs = figs if isinstance(figs, list) else [figs]
    for ax in figs[0].axes:
        t = ax.get_title()
        if t.startswith("ICA"):
            k = int(t[3:])
            ax.set_title(f"IC{k}\n{labels[k]} {proba[k]:.2f}", fontsize=8,
                         color="red" if k in exclude else "black")
    figs[0].suptitle(f"sub-{sub}: ICA components (red = removed)")
    figs[0].savefig(out / "figures" / "02_ica_components.png", dpi=120)
    plt.close("all")

    # Sanity plot: a blink before / after ICA at Fp1
    raw_clean = ica.apply(raw.copy())
    blinks = mne.preprocessing.find_eog_events(raw, ch_name="VEOG")
    if len(blinks):
        epo_b = mne.Epochs(raw, blinks, tmin=-0.5, tmax=0.5, baseline=None, preload=True, picks=["Fp1"])
        epo_a = mne.Epochs(raw_clean, blinks, tmin=-0.5, tmax=0.5, baseline=None, preload=True, picks=["Fp1"])
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(epo_b.times, epo_b.average().data[0] * 1e6, label="before ICA")
        ax.plot(epo_a.times, epo_a.average().data[0] * 1e6, label="after ICA")
        ax.set(xlabel="time from blink peak (s)", ylabel="Fp1 (µV)", title=f"sub-{sub}: average of {len(blinks)} blinks")
        ax.legend(); fig.tight_layout(); fig.savefig(out / "figures" / "03_blink_before_after.png", dpi=120)
        plt.close(fig)
        report["blink_amplitude_uV"] = {
            "before": round(float(np.ptp(epo_b.average().data) * 1e6), 1),
            "after": round(float(np.ptp(epo_a.average().data) * 1e6), 1),
        }

    # ---------------- low-pass, resample, save -----------------------------
    raw_clean.filter(None, C.LPASS, picks=["eeg", "eog"])
    raw_clean.resample(C.SFREQ_OUT)
    psd_steps["3 final (ICA, 0.1-30 Hz)"] = median_psd(raw_clean, fmax=100)
    assert raw_clean.info["sfreq"] == C.SFREQ_OUT
    assert not np.isnan(raw_clean.get_data()).any()

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for lab, (f, p, _) in psd_steps.items():
        ax.plot(f, p, label=lab)
    ax.axvline(C.LINE_FREQ, ls=":", color="grey")
    ax.set(xlabel="frequency (Hz)", ylabel="power (dB µV²/Hz)", title=f"sub-{sub} (game run, median over channels)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "figures" / "04_psd_steps.png", dpi=120)
    plt.close(fig)
    f, _, p = psd_steps["2 after Zapline"]
    _, _, p0 = psd_steps["1 raw (unfiltered)"]
    i60 = np.argmin(abs(f - C.LINE_FREQ))
    # 60 Hz peak height above its neighbours (±2-4 Hz), per channel
    nb = (abs(f - C.LINE_FREQ) > 2) & (abs(f - C.LINE_FREQ) < 4)
    peak0 = p0[:, i60] - p0[:, nb].mean(1)
    peak1 = p[:, i60] - p[:, nb].mean(1)
    report["line_noise_peak_dB"] = {"before_median": round(float(np.median(peak0)), 1),
                                    "before_max": round(float(peak0.max()), 1),
                                    "after_median": round(float(np.median(peak1)), 1),
                                    "after_max": round(float(peak1.max()), 1)}
    assert peak1.max() < 3, "Zapline left a 60 Hz peak > 3 dB on some channel"

    raw_clean.save(out / f"sub-{sub}_clean_raw.fif", overwrite=True)
    ica.save(out / f"sub-{sub}_ica.fif", overwrite=True)
    (out / f"sub-{sub}_preproc.json").write_text(json.dumps(report, indent=2, default=int))
    print(json.dumps(report, indent=2, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="001")
    main(ap.parse_args().sub)
