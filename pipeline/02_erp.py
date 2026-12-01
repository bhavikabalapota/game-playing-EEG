"""Step 2: events, epochs (fixed 150 µV rejection), ERPs (lab tasks) and overlap-corrected rERPs (game).

Usage:  python pipeline/02_erp.py --sub 001      (needs 01_preprocess.py output)
Output: derivatives/sub-XXX/*_erp.json, figures/05_* ... 08_*
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.stats import linear_regression_raw, permutation_cluster_test

import config as C

mne.set_log_level("WARNING")
COLORS = {"oddball/standard": "#7f7f7f", "oddball/rare": "#d62728", "gamble/loss": "#1f77b4",
          "gamble/win": "#2ca02c", "game/crash_wall": "#d62728", "game/crash_enemy": "#9467bd",
          "game/missile_hit": "#ff7f0e", "game/null": "#7f7f7f"}


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
def build_events(raw):
    """Return (events, event_id, info) after shift, de-duplication and overlap flags."""
    codes = {**C.LAB_EVENTS, **C.GAME_EVENTS, "game/enemy_lost": "S 98"}
    ev, ann_id = mne.events_from_annotations(raw, event_id={v: i + 1 for i, v in enumerate(codes.values())})
    event_id = {k: ann_id[v] for k, v in codes.items() if v in ann_id}
    sf = raw.info["sfreq"]
    info = {"n_raw": {k: int((ev[:, 2] == i).sum()) for k, i in event_id.items()}}

    # Decision/Rationale (paper): +40 ms photodiode delay for every stimulus trigger
    ev[:, 0] += int(round(C.TRIGGER_DELAY * sf))

    # Decision/Rationale (paper): keep only the first wall crash / star within 500 ms
    keep = np.ones(len(ev), bool)
    for name in C.DEDUP_EVENTS:
        idx = np.where(ev[:, 2] == event_id[name])[0]
        gaps = np.diff(ev[idx, 0]) / sf
        keep[idx[1:][gaps < C.DEDUP_WINDOW]] = False
    ev = ev[keep]
    info["n_after_dedup"] = {k: int((ev[:, 2] == i).sum()) for k, i in event_id.items()}

    # Our addition: how many game events have another game event within +/- 500 ms?
    game_codes = [event_id[k] for k in event_id if k.startswith("game/")]
    g = ev[np.isin(ev[:, 2], game_codes)]
    t = g[:, 0] / sf
    near = np.zeros(len(t), bool)
    near[1:] |= np.diff(t) < C.OVERLAP_WINDOW
    near[:-1] |= np.diff(t) < C.OVERLAP_WINDOW
    info["game_events_per_s"] = round(len(t) / (t[-1] - t[0]), 2)
    info["overlapped_fraction"] = {k: round(float(near[g[:, 2] == event_id[k]].mean()), 2)
                                   for k in event_id if k.startswith("game/")}
    return ev, event_id, info


def null_events(ev, event_id, sf, n, seed=0):
    """Paper: trial-count matched random time points during gameplay ('null epochs')."""
    g = ev[np.isin(ev[:, 2], [i for k, i in event_id.items() if k.startswith("game/")])]
    rng = np.random.default_rng(seed)
    onsets = np.sort(rng.integers(g[0, 0] + sf, g[-1, 0] - sf, n))
    return np.c_[onsets, np.zeros(n, int), np.full(n, 99)]


# ---------------------------------------------------------------------------
# Baseline regression (Alday 2019): baseline mean as covariate, not subtracted
# ---------------------------------------------------------------------------
def baseline_regression(epochs, conds, ch):
    """Fit y(t) = sum_c beta_c * I_c + gamma(t) * baseline for one channel.

    Returns condition ERPs (at the average baseline) and baseline-adjusted
    single trials (y - gamma * baseline) for statistics.
    """
    sub = epochs[conds]
    y = sub.get_data(picks=ch)[:, 0] * 1e6  # (n_trials, n_times) in µV
    bmask = (sub.times >= C.BASELINE[0]) & (sub.times < C.BASELINE[1])
    bl = y[:, bmask].mean(1)
    bl_c = bl - bl.mean()
    labels = np.array([list(sub.event_id.keys())[list(sub.event_id.values()).index(e)] for e in sub.events[:, 2]])
    X = np.column_stack([(labels == c).astype(float) for c in conds] + [bl_c])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    adjusted = y - np.outer(bl_c, beta[-1])
    erps = {c: beta[i] for i, c in enumerate(conds)}
    return erps, adjusted, labels, beta[-1]


def cluster_test(adjusted, labels, conds, times):
    """Single-subject cluster permutation test across trials (1-D, over time)."""
    a, b = adjusted[labels == conds[1]], adjusted[labels == conds[0]]
    post = times >= 0
    _, clusters, pvals, _ = permutation_cluster_test([a[:, post], b[:, post]], n_permutations=2000,
                                                     seed=1, out_type="mask", tail=0)
    sig = [(float(times[post][c][0]), float(times[post][c][-1]), float(p)) for c, p in zip(clusters, pvals) if p < 0.05]
    return sig


def reject_epochs(epochs, name, out):
    """Fixed peak-to-peak rejection (see config.REJECT). Returns cleaned epochs + stats."""
    n_in = len(epochs)
    clean = epochs.copy().pick("eeg").drop_bad(reject=C.REJECT)
    causes = [ch for log in clean.drop_log for ch in log if ch not in ("IGNORED", "USER")]
    fig = clean.plot_drop_log(show=False, subject=name)
    fig.savefig(out / "figures" / f"05_rejection_{name}.png", dpi=100); plt.close(fig)
    return clean, {"n_in": n_in, "n_dropped": n_in - len(clean),
                   "pct_dropped": round(100 * (n_in - len(clean)) / n_in, 1),
                   "top_channels": sorted(set(causes), key=causes.count, reverse=True)[:5]}


def main(sub: str):
    out = C.deriv_dir(sub)
    raw = mne.io.read_raw_fif(out / f"sub-{sub}_clean_raw.fif", preload=True)
    sf = raw.info["sfreq"]
    ev, event_id, report = build_events(raw)
    assert report["n_raw"]["oddball/rare"] > 0 and report["n_raw"]["game/missile_hit"] > 0

    # ======================= Lab tasks: ERPs ================================
    lab_id = {k: event_id[k] for k in C.LAB_EVENTS if k in event_id}
    epo_lab = mne.Epochs(raw, ev, lab_id, C.TMIN, C.TMAX, baseline=None, preload=True,
                         reject_by_annotation=True, on_missing="warn")
    # rejection is reported per task (oddball block is noisier than gambling)
    parts = []
    for task in ("oddball", "gamble"):
        try:
            sub_epo = epo_lab[task]
        except KeyError:  # e.g. sub-002/003/005 have no gambling triggers
            continue
        if len(sub_epo) == 0:
            continue
        clean, report[f"rejection_{task}"] = reject_epochs(sub_epo, task, out)
        parts.append(clean)
    epo_lab = mne.concatenate_epochs(parts)

    results, panels = {}, []
    for comp, conds in {"P3": ["oddball/standard", "oddball/rare"], "RewP": ["gamble/loss", "gamble/win"]}.items():
        ch, (t0, t1) = C.ROI[comp]
        if not all(c in epo_lab.event_id and len(epo_lab[c]) for c in conds):
            results[comp] = "no triggers for this subject"
            continue
        erps, adj, labels, gamma = baseline_regression(epo_lab, conds, ch)
        win = (epo_lab.times >= t0) & (epo_lab.times <= t1)
        sig = cluster_test(adj, labels, conds, epo_lab.times)
        results[comp] = {
            "channel": ch, "n_trials": {c: int((labels == c).sum()) for c in conds},
            f"mean_{int(t0*1000)}_{int(t1*1000)}ms_uV": {c: round(float(erps[c][win].mean()), 2) for c in conds},
            "significant_clusters_s": sig,
        }
        panels.append((comp, ch, conds, erps, sig, (labels == conds[0]).sum(), (labels == conds[1]).sum()))

        # Sanity: topography of the difference in the component window
        diff = epo_lab[conds[1]].average().apply_baseline(C.BASELINE)
        diff = mne.combine_evoked([diff, epo_lab[conds[0]].average().apply_baseline(C.BASELINE)], weights=[1, -1])
        fig = diff.plot_joint(times=[(t0 + t1) / 2], title=f"sub-{sub} {comp}: {conds[1]} - {conds[0]}", show=False)
        fig.savefig(out / "figures" / f"06_{comp}_joint.png", dpi=110); plt.close(fig)
    report["lab_erps"] = results

    # ======================= Game: plain average vs rERP =====================
    game_names = ["game/crash_wall", "game/crash_enemy", "game/missile_hit"]
    game_id = {k: event_id[k] for k in event_id if k.startswith("game/")}
    nul = null_events(ev, event_id, sf, n=int(np.median([report["n_after_dedup"][k] for k in game_names])))
    epo_game = mne.Epochs(raw, np.r_[ev[np.isin(ev[:, 2], list(game_id.values()))], nul],
                          {**{k: game_id[k] for k in game_names}, "game/null": 99},
                          C.TMIN, C.TMAX, baseline=C.BASELINE, preload=True, reject_by_annotation=True,
                          event_repeated="drop")
    epo_game, report["rejection_game"] = reject_epochs(epo_game, "game", out)
    plain = {k: epo_game[k].average(picks="Pz").data[0] * 1e6 for k in game_names + ["game/null"]}

    # Decision/Rationale: game events are ~1 s apart, so single-event averages are
    # contaminated by neighbours. linear_regression_raw (Smith & Kutas 2015)
    # models ALL game events at once (incl. shoot + enemy lost as nuisance).
    first = ev[np.isin(ev[:, 2], list(game_id.values())), 0].min() / sf - 2
    raw_game = raw.copy().crop(tmin=max(first, 0))
    ev_game = ev[np.isin(ev[:, 2], list(game_id.values()))].copy()
    ev_game[:, 0] -= raw_game.first_samp - raw.first_samp
    rerp = linear_regression_raw(raw_game, ev_game, game_id, tmin=C.TMIN, tmax=C.TMAX,
                                 reject=dict(eeg=150e-6), picks="eeg")
    rerp_pz = {k: rerp[k].copy().apply_baseline(C.BASELINE).pick(["Pz"]).data[0] * 1e6 for k in game_names}
    report["game_P3_300_500ms_uV_Pz"] = {
        k: {"plain_average": round(float(plain[k][(epo_game.times >= .3) & (epo_game.times <= .5)].mean()), 2),
            "rERP": round(float(rerp_pz[k][(rerp[k].times >= .3) & (rerp[k].times <= .5)].mean()), 2)}
        for k in game_names}
    report["game_P3_300_500ms_uV_Pz"]["game/null"] = round(
        float(plain["game/null"][(epo_game.times >= .3) & (epo_game.times <= .5)].mean()), 2)

    # ======================= Summary figure (for the slide) =================
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9), sharex=True)
    t = epo_lab.times
    bmask = (t >= C.BASELINE[0]) & (t < C.BASELINE[1])
    for ax, (comp, ch, conds, erps, sig, n0, n1) in zip(axes[:2], panels):
        # display only: shift both conditions by ONE common constant so the
        # baseline sits at 0 (the condition difference is unchanged)
        off = np.mean([erps[c][bmask].mean() for c in conds])
        w0, w1 = C.ROI[comp][1]
        ax.axvspan(w0, w1, color="0.92", lw=0)
        for c, n in zip(conds, (n0, n1)):
            ax.plot(t, erps[c] - off, color=COLORS[c], lw=2, label=f"{c.split('/')[1]} (n={n})")
        for s0, s1, p in sig:
            ax.axvspan(s0, s1, ymin=0, ymax=0.04, color="gold", lw=0)
        d = erps[conds[1]][(t >= w0) & (t <= w1)].mean() - erps[conds[0]][(t >= w0) & (t <= w1)].mean()
        ax.set_title(f"{comp} at {ch}: {conds[1].split('/')[1]} − {conds[0].split('/')[1]} "
                     f"= {d:+.1f} µV ({int(w0*1000)}–{int(w1*1000)} ms)", fontsize=9.5)
    tg = epo_game.times
    ax = axes[2]
    ax.axvspan(0.3, 0.5, color="0.92", lw=0)
    for k in game_names:
        ax.plot(tg, plain[k], color=COLORS[k], lw=1, ls="--")
        ax.plot(rerp[k].times, rerp_pz[k], color=COLORS[k], lw=2, label=k.split("/")[1].replace("_", " "))
    ax.plot(tg, plain["game/null"], color=COLORS["game/null"], lw=1.5, label="null (random)")
    ax.set_title("Game at Pz: rERP (solid) vs plain average (dashed)", fontsize=10)
    for ax in axes:
        ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("time (s)"); ax.legend(fontsize=7, frameon=False, loc="upper left")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("µV")
    fig.text(0.01, 0.01, f"sub-{sub} · grey = analysis window · gold bar = cluster p < .05 (permutation across trials) · "
             "lab ERPs from baseline regression", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "figures" / "08_summary_erps.png", dpi=200)
    plt.close(fig)

    # Save evoked responses (baseline-subtracted, for butterfly plots / M4 group averages)
    evokeds = [epo_lab[c].average().apply_baseline(C.BASELINE) for c in epo_lab.event_id if len(epo_lab[c])]
    evokeds += [epo_game[k].average() for k in game_names + ["game/null"]]
    for k in game_names:
        e = rerp[k].copy().apply_baseline(C.BASELINE); e.comment = f"rERP {k}"; evokeds.append(e)
    mne.write_evokeds(out / f"sub-{sub}_erp-ave.fif", evokeds, overwrite=True)

    report["events"] = {k: report.pop(k) for k in ["n_raw", "n_after_dedup", "game_events_per_s", "overlapped_fraction"]}
    (out / f"sub-{sub}_erp.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="001")
    main(ap.parse_args().sub)
