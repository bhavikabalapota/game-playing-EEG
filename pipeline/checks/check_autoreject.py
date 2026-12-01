"""Why we do NOT use autoreject: its result depends on the random seed (sub-001 oddball).

Usage: python pipeline/checks/check_autoreject.py   (needs 01_preprocess.py output)
"""
import importlib
import json
import sys
from pathlib import Path

import mne
import numpy as np
from autoreject import AutoReject, get_rejection_threshold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
erp = importlib.import_module("02_erp")
mne.set_log_level("ERROR")
SUB = "001"

raw = mne.io.read_raw_fif(C.DERIV / f"sub-{SUB}" / f"sub-{SUB}_clean_raw.fif", preload=True)
ev, eid, _ = erp.build_events(raw)
ep = mne.Epochs(raw, ev, {k: eid[k] for k in ["oddball/standard", "oddball/rare"]}, C.TMIN, C.TMAX,
                baseline=C.BASELINE, preload=True, picks="eeg")
ptp = np.ptp(ep.get_data(), axis=2).max(1)
res = {"n_epochs": len(ep), "autoreject_local_dropped_by_seed": {}, "fixed_150uV_dropped": int((ptp > 150e-6).sum())}
for seed in (11, 12, 13):
    _, log = AutoReject(random_state=seed, n_jobs=4, verbose=False).fit_transform(ep.copy(), return_log=True)
    res["autoreject_local_dropped_by_seed"][seed] = int(log.bad_epochs.sum())
res["autoreject_global_threshold_uV"] = round(get_rejection_threshold(ep, random_state=1)["eeg"] * 1e6, 1)
(C.deriv_dir(SUB) / "check_autoreject.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
