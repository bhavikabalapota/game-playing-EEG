"""Central configuration for the Beans pipeline (ds003517, Cavanagh & Castellanos 2016).

Every parameter that a reviewer might ask about lives here, with a
`Decision/Rationale` comment. Scripts import from this file only.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
BIDS_ROOT = ROOT / "ds003517"          # downloaded with scripts/download_data.py
DERIV = ROOT / "derivatives"           # git-ignored, all intermediate files
TASK = "ContinuousVideoGamePlay"
RUNS = {"lab": "01", "game": "02"}     # run-01 = oddball + gambling, run-02 = game


def bids_base(sub: str, run: str) -> Path:
    return BIDS_ROOT / f"sub-{sub}" / "eeg" / f"sub-{sub}_task-{TASK}_run-{run}"


def deriv_dir(sub: str) -> Path:
    d = DERIV / f"sub-{sub}"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------
# Channels & reference
# ----------------------------------------------------------------------------
EOG_CHANNELS = ["VEOG", "HEOG"]
ONLINE_REF = "CPz"
# Decision/Rationale: keep all 63 scalp channels (authors dropped TP9/10, FT9/10).
# Bad-channel detection decides per subject instead of a blanket removal.
# Decision/Rationale: average reference after interpolation (same as authors);
# CPz (online reference) is re-created by adding it as a flat channel first.
MONTAGE = "standard_1005"  # positions in the .set files are NaN

# ----------------------------------------------------------------------------
# Line noise
# ----------------------------------------------------------------------------
LINE_FREQ = 60.0  # recorded in the US
# Decision/Rationale: Zapline (DSS) removes the 60 Hz spatial component before
# bad-channel detection and ICA, which both see broadband data. A notch filter
# would leave a spectral hole and can ring.
# Decision/Rationale: 6 components. Tested on sub-001 game run (47 min): with 3
# the 60 Hz peak stayed 6 dB above neighbours on the worst channel (line noise
# drifts over the session); with 6 it is <= 0.5 dB. Zapline removes only the
# line-frequency part of these components, so the ERP band is untouched.
ZAPLINE_NREMOVE = 6

# ----------------------------------------------------------------------------
# Filters (zero-phase FIR, MNE defaults: firwin, hamming)
# ----------------------------------------------------------------------------
# Decision/Rationale: filter the CONTINUOUS data (authors filtered 4 s epochs);
# a 0.1 Hz high-pass needs ~33 s filter length, epochs are too short for that.
HPASS = 0.1
# Decision/Rationale: 30 Hz instead of authors' 20 Hz keeps a bit more of the
# P3/RewP shape; both are far below 60 Hz.
LPASS = 30.0
ICA_HPASS = 1.0   # ICA is fitted on a 1 Hz high-passed copy (drift hurts ICA)
SFREQ_OUT = 250.0  # same as authors' classification data; halves compute time

# ----------------------------------------------------------------------------
# Bad channels (PyPREP)
# ----------------------------------------------------------------------------
PREP_RANSAC = True
PREP_SEED = 42
MAX_BAD_FRACTION = 0.15  # sanity check: abort if > 15 % of channels are bad

# ----------------------------------------------------------------------------
# ICA
# ----------------------------------------------------------------------------
ICA_METHOD = "picard"
ICA_FIT_PARAMS = dict(extended=True, ortho=False)  # = extended Infomax, needed by ICLabel
ICA_N_COMPONENTS = 0.999   # explained variance; rank is reduced by interpolation + avg ref
ICA_SEED = 97
# Decision/Rationale: drop components ICLabel calls eye / heart / muscle /
# line / channel noise with p > 0.80. Authors only removed eye ICs; we also
# report the EOG correlation (their criterion) as a cross-check.
ICLABEL_REJECT = ["eye blink", "heart beat", "muscle artifact", "line noise", "channel noise"]
ICLABEL_THRESH = 0.80

# ----------------------------------------------------------------------------
# Events (trigger codes as in the BIDS `value` column)
# ----------------------------------------------------------------------------
LAB_EVENTS = {
    "oddball/standard": "S 22",
    "oddball/rare": "S 25",
    "gamble/loss": "S 51",
    "gamble/win": "S 52",
}
GAME_EVENTS = {
    "game/shoot": "S 90",
    "game/crash_wall": "S 91",
    "game/crash_enemy": "S 92",
    "game/star": "S 93",
    "game/ammo": "S 94",
    "game/missile_hit": "S 97",
}
# Decision/Rationale (paper): wall crashes and stars come in streaks, keep
# only the first one within 500 ms.
DEDUP_EVENTS = ["game/crash_wall", "game/star"]
DEDUP_WINDOW = 0.5
# Decision/Rationale (paper): photodiode delay of 40 ms between trigger and
# screen -> shift all stimulus triggers by +40 ms.
TRIGGER_DELAY = 0.040
OVERLAP_WINDOW = 0.5  # flag game events with another event within +/- 500 ms

# ----------------------------------------------------------------------------
# Epochs / ERPs
# ----------------------------------------------------------------------------
TMIN, TMAX = -0.2, 0.8
BASELINE = (-0.2, 0.0)  # used as a regression covariate, not subtracted
ROI = {"P3": ("Pz", (0.30, 0.50)), "RewP": ("FCz", (0.25, 0.35))}
# Decision/Rationale: fixed peak-to-peak rejection (150 µV, after ICA) instead of
# autoreject. Tested on sub-001 (oddball, 200 epochs): autoreject (local) dropped
# 10, 101 or 109 epochs depending only on random_state, with per-channel thresholds
# around 23 µV; its global threshold was 49 µV for oddball but 344 µV for the game.
# A fixed 150 µV drops 7 % oddball / 0 % gambling / 0.3 % game, is deterministic,
# identical for all tasks, and close to the authors' 3.27 % (FASTER).
REJECT = dict(eeg=150e-6)
