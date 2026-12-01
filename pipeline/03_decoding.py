"""Step 3: time-resolved decoding (oddball rare vs standard) + transfer to game events.

Usage:  python pipeline/03_decoding.py --sub 001   (needs 01_preprocess.py output)
Output: derivatives/sub-XXX/sub-XXX_decoding.json, figures/09_decoding.png

Design decisions (all leakage-free):
- Features: 64 channels at one time point (time-resolved), 250 Hz, epochs -0.2..0.8 s,
  baseline -200..0 ms subtracted per epoch (label-agnostic, so no leakage).
- Classifier: StandardScaler -> shrinkage LDA (Ledoit-Wolf), equal priors.
  The scaler is INSIDE the sklearn pipeline, so in cross-validation it is fitted
  on the training folds only.
- Imbalance (40 rare vs ~150 standard): metric = ROC AUC (threshold-free, 0.5 = chance),
  equal LDA priors, stratified 5-fold CV.
- Chance level: label-permutation null (max over post-stimulus time -> corrected threshold).
- Transfer (authors' "transfer bias"): fit on ALL oddball epochs, score game epochs
  (event vs random 'null' epochs from the same game). AUC > 0.5 = event looks more
  'rare-like' than ongoing gameplay. Two normalisations of the game features:
    A "train": game data scaled with the oddball training mean/SD (standard ML default)
    B "game": game data z-scored with its OWN mean/SD, pooled over events + null
       (unsupervised, uses no event/null labels -> no leakage)
  Note: a pure mean offset between domains cannot change an AUC computed within the
  game (it shifts every score equally); only per-channel scale differences can.
"""
import argparse
import importlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

erp = importlib.import_module("02_erp")
mne.set_log_level("WARNING")
N_PERM = 100
GAME = ["game/crash_wall", "game/crash_enemy", "game/missile_hit"]
# Decision/Rationale: control events. Stars/ammo are frequent, low-salience pickups.
# If they transfer as strongly as crashes, the classifier detects "something
# happened on screen", not "this looks like an oddball target".
CONTROL = ["game/star", "game/ammo"]


def make_clf():
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))


def auc_per_time(scores, y):
    return np.array([roc_auc_score(y, scores[:, t]) for t in range(scores.shape[1])])


def main(sub: str):
    out = C.deriv_dir(sub)
    raw = mne.io.read_raw_fif(out / f"sub-{sub}_clean_raw.fif", preload=True)
    sf = raw.info["sfreq"]
    ev, event_id, _ = erp.build_events(raw)
    rep = {}

    # ---------------- oddball epochs (same cleaning as 02_erp) ----------------
    odd = mne.Epochs(raw, ev, {k: event_id[k] for k in ["oddball/standard", "oddball/rare"]}, C.TMIN, C.TMAX,
                     baseline=C.BASELINE, preload=True, reject_by_annotation=True, picks="eeg")
    odd = odd.drop_bad(reject=C.REJECT)  # same rejection as 02_erp.py
    X = odd.get_data()
    y = (odd.events[:, 2] == event_id["oddball/rare"]).astype(int)
    times = odd.times
    rep["n_trials"] = {"rare": int(y.sum()), "standard": int((1 - y).sum())}

    # ---------------- within-task decoding (cross-validated) ------------------
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    sl = SlidingEstimator(make_clf(), scoring="roc_auc", n_jobs=4, verbose=False)
    auc = cross_val_multiscore(sl, X, y, cv=cv).mean(0)
    rng = np.random.default_rng(0)
    post = times > 0
    null_max = np.array([cross_val_multiscore(sl, X, rng.permutation(y), cv=cv).mean(0)[post].max()
                         for _ in range(N_PERM)])
    thr = float(np.quantile(null_max, 0.95))
    assert abs(auc[times < 0].mean() - 0.5) < 0.1, "pre-stimulus AUC far from chance -> leakage?"
    rep["oddball_within"] = {"peak_auc": round(float(auc[post].max()), 3),
                             "peak_time_s": round(float(times[post][auc[post].argmax()]), 3),
                             "prestim_mean_auc": round(float(auc[times < 0].mean()), 3),
                             "perm_threshold_auc_max_stat": round(thr, 3),
                             "significant_times_s": [round(float(t), 3) for t in times[post][auc[post] > thr]][:1]
                             + [round(float(t), 3) for t in times[post][auc[post] > thr]][-1:]}

    # ---------------- transfer to the game -----------------------------------
    game_ids = {k: event_id[k] for k in GAME + CONTROL}
    nul = erp.null_events(ev, event_id, sf, n=400, seed=1)
    gev = np.r_[ev[np.isin(ev[:, 2], list(game_ids.values()))], nul]
    game = mne.Epochs(raw, gev, {**game_ids, "game/null": 99}, C.TMIN, C.TMAX, baseline=C.BASELINE,
                      preload=True, reject_by_annotation=True, picks="eeg", event_repeated="drop")
    game.drop_bad(reject=C.REJECT)
    Xg = game.get_data()
    assert game.ch_names == odd.ch_names

    fitted = [make_clf().fit(X[:, :, t], y) for t in range(len(times))]  # one model per time point
    sc_train = np.stack([m.decision_function(Xg[:, :, t]) for t, m in enumerate(fitted)], 1)
    sc_game = np.stack([m[-1].decision_function(StandardScaler().fit_transform(Xg[:, :, t]))
                        for t, m in enumerate(fitted)], 1)
    is_null = game.events[:, 2] == 99
    rep["transfer"] = {}
    curves = {}
    w = (times >= 0.3) & (times <= 0.5)
    for k in GAME + CONTROL:
        sel = (game.events[:, 2] == game_ids[k]) | is_null
        yy = (game.events[sel, 2] == game_ids[k]).astype(int)
        res = {}
        for norm, sc in (("train", sc_train), ("game", sc_game)):
            a = auc_per_time(sc[sel], yy)
            pmax = np.array([auc_per_time(sc[sel], rng.permutation(yy))[post].max() for _ in range(200)])
            t95 = float(np.quantile(pmax, 0.95))
            curves[(k, norm)] = a
            res[norm] = {"auc_300_500ms": round(float(a[w].mean()), 3), "peak_auc": round(float(a[post].max()), 3),
                         "peak_time_s": round(float(times[post][a[post].argmax()]), 3),
                         "perm_threshold": round(t95, 3), "any_significant": bool((a[post] > t95).any())}
        res["n_events"], res["n_null"] = int(yy.sum()), int((1 - yy).sum())
        rep["transfer"][k] = res

    # domain shift diagnostics: per-channel SD ratio game/oddball (what normalisation B corrects)
    sd_ratio = Xg.std(axis=(0, 2)) / X.std(axis=(0, 2))
    rep["domain_shift_sd_ratio_game_over_oddball"] = {"median": round(float(np.median(sd_ratio)), 2),
                                                      "min": round(float(sd_ratio.min()), 2),
                                                      "max": round(float(sd_ratio.max()), 2)}

    # ---------------- figure -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    ax = axes[0]
    ax.plot(times, auc, color="#d62728", lw=2, label=f"rare vs standard (5-fold CV)")
    ax.axhline(thr, color="0.5", ls="--", lw=1, label="permutation 95% (max-stat)")
    ax.set_title(f"sub-{sub}: oddball decoding (LDA, scaler fit in train folds)", fontsize=10)
    ax = axes[1]
    cols = {"game/crash_wall": "#d62728", "game/crash_enemy": "#9467bd", "game/missile_hit": "#ff7f0e",
            "game/star": "#9e9e9e", "game/ammo": "#bdbdbd"}
    for k in GAME + CONTROL:
        ax.plot(times, curves[(k, "train")], color=cols[k], lw=2, label=f"{k.split('/')[1]} (A: train scaling)")
        ax.plot(times, curves[(k, "game")], color=cols[k], lw=1, ls="--")
    ax.set_title("Transfer: oddball classifier → game event vs null (dashed: B, game z-scored)", fontsize=10)
    for ax in axes:
        ax.axhline(0.5, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("time (s)"); ax.legend(fontsize=7, frameon=False, loc="upper left")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("ROC AUC")
    fig.tight_layout(); fig.savefig(out / "figures" / "09_decoding.png", dpi=200); plt.close(fig)

    (out / f"sub-{sub}_decoding.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="001")
    main(ap.parse_args().sub)
