"""Ablation: does Zapline change anything downstream? (sub-001, lab run only)

Runs the preprocessing twice, identical except for Zapline, and compares
bad channels, ICLabel decisions and the final oddball ERP.
Usage: python pipeline/checks/check_zapline.py
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
pre = __import__("01_preprocess")

mne.set_log_level("ERROR")
SUB = "001"


def branch(use_zapline: bool):
    raw = pre.load_run(SUB, C.RUNS["lab"])
    if use_zapline:
        raw = pre.zapline(raw)
    raw.filter(C.HPASS, None, picks=["eeg", "eog"])
    nc = NoisyChannels(raw.copy().pick("eeg"), random_state=C.PREP_SEED)
    nc.find_all_bads(ransac=True)
    bads = sorted(nc.get_bads())
    raw.info["bads"] = bads
    raw.interpolate_bads(reset_bads=True)
    raw = mne.add_reference_channels(raw, C.ONLINE_REF); raw.set_montage(C.MONTAGE)
    raw.set_eeg_reference("average")
    ri = raw.copy().filter(1, None, picks=["eeg", "eog"]).resample(C.SFREQ_OUT)
    rank = mne.compute_rank(ri, rank=None)["eeg"]
    ica = mne.preprocessing.ICA(rank, method="picard", fit_params=C.ICA_FIT_PARAMS, random_state=C.ICA_SEED, max_iter="auto")
    ica.fit(ri, picks="eeg")
    ic = label_components(ri, ica, method="iclabel")
    labels = ic["labels"]
    ica.exclude = [i for i, (l, p) in enumerate(zip(labels, ic["y_pred_proba"]))
                   if l in C.ICLABEL_REJECT and p > C.ICLABEL_THRESH]
    clean = ica.apply(raw.copy()).filter(None, C.LPASS).resample(C.SFREQ_OUT)
    ev, ids = mne.events_from_annotations(clean, event_id={"S 22": 1, "S 25": 2})
    ev[:, 0] += int(round(C.TRIGGER_DELAY * C.SFREQ_OUT))
    ep = mne.Epochs(clean, ev, {"std": 1, "rare": 2}, C.TMIN, C.TMAX, baseline=C.BASELINE, preload=True, picks="eeg")
    diff = ep["rare"].average().data - ep["std"].average().data
    return {"bads": bads, "rank": int(rank),
            "labels": {l: labels.count(l) for l in set(labels)},
            "excluded": {l: sum(labels[i] == l for i in ica.exclude) for l in set(labels[i] for i in ica.exclude)},
            }, diff * 1e6, ep.times, ep.ch_names


a, da, t, chs = branch(True)
b, db, _, _ = branch(False)
pz = chs.index("Pz"); w = (t >= .3) & (t <= .5)
res = {
    "with_zapline": a, "without_zapline": b,
    "P3_diff_Pz_300_500_uV": {"with": round(float(da[pz, w].mean()), 2), "without": round(float(db[pz, w].mean()), 2)},
    "max_abs_ERP_difference_uV": round(float(np.abs(da - db).max()), 2),
    "corr_difference_waves_all_channels": round(float(np.corrcoef(da.ravel(), db.ravel())[0, 1]), 3),
}
out = C.deriv_dir(SUB) / "check_zapline.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
