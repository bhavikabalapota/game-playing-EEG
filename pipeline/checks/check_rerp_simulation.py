"""Sanity check: can our rERP (linear_regression_raw) recover KNOWN responses
with sub-001's real game event timing (heavy overlap, shoot -> missile hit 22-490 ms)?

Ground truth: each event type gets a known kernel; data = sum of kernels at the
real event times + noise. Compare plain averages and rERPs with the truth.
Usage: python pipeline/checks/check_rerp_simulation.py
"""
import importlib
import json
import sys
from pathlib import Path

import mne
import numpy as np
from mne.stats import linear_regression_raw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
erp = importlib.import_module("02_erp")
mne.set_log_level("ERROR")
SUB = "001"

raw = mne.io.read_raw_fif(C.DERIV / f"sub-{SUB}" / f"sub-{SUB}_clean_raw.fif", preload=False)
sf = raw.info["sfreq"]
ev, event_id, _ = erp.build_events(raw)
game_ids = {k: v for k, v in event_id.items() if k.startswith("game/")}
gev = ev[np.isin(ev[:, 2], list(game_ids.values()))].copy()
gev[:, 0] -= gev[0, 0] - int(5 * sf)  # start 5 s into the simulated recording
n = gev[-1, 0] + int(5 * sf)

t = np.arange(int(C.TMIN * sf), int(C.TMAX * sf) + 1) / sf
g = lambda mu, sd, amp: amp * np.exp(-0.5 * ((t - mu) / sd) ** 2)
truth = {  # µV, one channel
    "game/shoot": g(0.15, 0.04, -3.0),            # motor-ish negativity
    "game/missile_hit": g(0.40, 0.08, 2.0),
    "game/crash_enemy": g(0.35, 0.08, 4.0),
    "game/crash_wall": g(0.35, 0.08, 3.0),
    "game/star": g(0.30, 0.08, 1.0),
    "game/ammo": g(0.30, 0.08, 1.0),
    "game/enemy_lost": np.zeros_like(t),
}
rng = np.random.default_rng(0)
x = np.zeros(n)
for code_name, code in game_ids.items():
    for s in gev[gev[:, 2] == code, 0]:
        x[s + int(C.TMIN * sf): s + int(C.TMIN * sf) + len(t)] += truth[code_name]
noise = np.cumsum(rng.normal(0, 1, n)); noise -= np.convolve(noise, np.ones(250) / 250, "same")  # 1/f-ish
x = x + 2.0 * noise / noise.std()
sim = mne.io.RawArray(x[None] * 1e-6, mne.create_info(["Pz"], sf, "eeg"))

rerp = linear_regression_raw(sim, gev, game_ids, tmin=C.TMIN, tmax=C.TMAX, reject=None)
ep = mne.Epochs(sim, gev, game_ids, C.TMIN, C.TMAX, baseline=None, preload=True, event_repeated="drop")
w = (t >= 0.3) & (t <= 0.5)
res = {}
for k in ["game/crash_wall", "game/crash_enemy", "game/missile_hit", "game/shoot"]:
    tr = truth[k]
    pa = ep[k].average().data[0] * 1e6
    rr = rerp[k].data[0] * 1e6
    res[k] = {"true_300_500": round(float(tr[w].mean()), 2),
              "plain_avg_300_500": round(float(pa[w].mean()), 2),
              "rERP_300_500": round(float(rr[w].mean()), 2),
              "rmse_plain": round(float(np.sqrt(np.mean((pa - tr) ** 2))), 2),
              "rmse_rERP": round(float(np.sqrt(np.mean((rr - tr) ** 2))), 2)}
out = C.deriv_dir(SUB) / "check_rerp_simulation.json"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
