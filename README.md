# Team „Beans“: Game-playing EEG replication

**EEG course WS 26/27** · [course milestones](https://www.s-ccs.de/course_EEG/milestones.html) · [project description](https://www.s-ccs.de/course_EEG/semesterproject.html)

**Team:** Bhavika Balapota · Jasdeep Singh · Manmeet Kholi

We re-analyse the EEG data from **Cavanagh & Castellanos (2016)**, *"Identification of canonical neural events during continuous gameplay of an 8-bit style video game"*, NeuroImage 133 ([doi:10.1016/j.neuroimage.2016.02.075](https://doi.org/10.1016/j.neuroimage.2016.02.075)), dataset [OpenNeuro ds003517](https://openneuro.org/datasets/ds003517). We use **MNE-Python** and a pipeline that deliberately differs from the authors', to test whether their result is robust.

---

## Status

| Milestone | What | Status | File |
|---|---|---|---|
| M1 | Paper, dataset, research question | ✅ submitted | `M1_Balapota_Singh_Kholi.pptx` |
| M2 | Authors' vs our pipeline, data loaded, raw-data plot | ✅ ready to submit | `M2_Balapota_Singh_Kholi.pptx` |
| M3 | Pipeline implemented, **one subject** analysed | ⏳ next | – |
| M4 | Pipeline runs on **all subjects** + sanity checks | ⏳ | – |
| M5 | Replicated or not + one extra analysis | ⏳ | – |
| Hand-in | Code + poster (deadline **10.03.2027**) | ⏳ | – |

Milestone slides go on ILIAS by **10:00 on the Monday** before each Wednesday meeting. Always use the official template from the ILIAS milestone page (not stored in this repo).

---

## The study in 60 seconds

17 participants did three tasks while 63-channel EEG was recorded:

1. **Visual oddball:** many standard stimuli and a few rare ones. Rare targets produce a large **P3** (a "salience" signal at Pz, ~300–500 ms).
2. **Gambling ("two doors"):** win or lose. Wins vs losses produce the **reward positivity** (FCz, ~250–350 ms).
3. **Video game *Escape from Asteroid Axon*:** 30 min of an 8-bit space shooter (one participant played 45 min). The game sends a trigger for every event (crash, missile hit, star, ...).

**The authors' approach:** train a classifier on tasks 1 and 2 and apply it to the game events.
**Their finding:** wall crashes, enemy crashes and missile hits look like **oddball targets** (P3 range), and missile hits also look like **gambling wins**.

### Our research question (from M1)
> Do goal-oriented events during continuous video gameplay evoke the same canonical EEG patterns as controlled lab events?

- **H1:** Crashes and missile hits resemble oddball targets in the P3 time range (salience).
- **H2:** Missile hits on enemies resemble gambling wins (appetitive).

**Analysis type:** decoding + ERP.

> The authors also ran the whole classification on the **first derivative** of the EEG (emphasises fast, early effects) and compared game events with random gameplay "null epochs". Both are worth replicating.

---

## Setup

```bash
git clone <this repo> && cd <repo>
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# download the data (~6.7 GB, not in git). Re-run to resume.
python scripts/download_data.py                    # everything
python scripts/download_data.py --subjects 001     # just one subject to start
```

The data lands in `./ds003517/` (BIDS format), which is git-ignored. **Never commit data.**

### Reproduce the M2 slides
```bash
python M2/plot_template_figs.py   # -> M2/figures/*.png
python M2/fill_template.py        # -> M2_Balapota_Singh_Kholi.pptx
# fill_template.py needs the empty M2 template from ILIAS: save it as M2_NAME_NAME_NAME.pptx in the repo root
# (or point to it with M2_TEMPLATE=/path/to/template.pptx)
```

---

## Repo layout

```
.
├── README.md
├── requirements.txt
├── scripts/
│   └── download_data.py        # fetches ds003517 from OpenNeuro's public S3
├── M1_Balapota_Singh_Kholi.pptx
├── M2_Balapota_Singh_Kholi.pptx  # our M2 submission
├── M2/
│   ├── plot_template_figs.py   # continuous-EEG + PSD figures (sub-001)
│   ├── fill_template.py        # builds the M2 deck from the template
│   ├── figures/
│   └── old_draft/              # first single-slide draft (superseded, ignore)
└── ds003517/                   # data (git-ignored, see Setup)
```

As we grow, put analysis notebooks in `notebooks/` and reusable functions in `src/` (as the course suggests).

---

## Dataset cheat sheet (ds003517)

- **17 subjects** (`sub-001` … `sub-017`), BrainVision actiCHamp, **500 Hz**, **63 EEG channels + VEOG + HEOG**.
- Recorded with **CPz as the reference** (CPz is not in the files) and AFz as ground. Power line is **60 Hz** (recorded in the US).
- EEGLAB format (`.set` + `.fdt`). Load with:
  ```python
  raw = mne.io.read_raw_eeglab("ds003517/sub-001/eeg/sub-001_task-ContinuousVideoGamePlay_run-02_eeg.set", preload=True)
  raw.set_channel_types({"VEOG": "eog", "HEOG": "eog"})
  ```
- **run-01** (~14 min) = oddball + gambling. **run-02** = the game (~30 min of play; the recording can be longer, e.g. 46 min for sub-001).
- Use the `value` column of `*_events.tsv` (trigger codes), **not** `trial_type` (see known issues).

| Code | Event | Task |
|---|---|---|
| `S 22` / `S 25` | Oddball standard / rare | run-01 |
| `S 51` / `S 52` | Gambling loss / win | run-01 |
| `S 90` | Shoot button | game |
| `S 91` | Crash into wall | game |
| `S 92` | Crash into enemy | game |
| `S 93` | Collect star | game |
| `S 94` | Collect ammo | game |
| `S 97` | Missile hits enemy | game |
| `S 98` | Enemy lost (hit other enemy / wall / scrolled off) | game |
| `S 99` | Game over | game |
| `S100`, `S101`, … | Start of game 1, 2, … | game |

(Codes from the authors' header in `ds003517/code/ExAAx_Preprocess.m`.)

**Typical counts:**
- **Oddball:** ~160 standard / ~40 rare.
- **Gambling:** 40 win / 40 loss in most subjects.
- **Game (sub-001):** 1,382 shots, 1,228 stars, 766 missile hits, 247 wall crashes, 150 enemy crashes, 117 ammo. Across subjects, **~1.2 game events/s** (range 0.8–1.9).

---

## ⚠️ Known data issues (read before analysing)

1. **No gambling triggers in the EEG of `sub-002`, `sub-003`, `sub-005`.** The paper confirms this: "for three participants, triggers failed to occur in the gambling task", so all gambling analyses use **N = 14**. We do the same. `sub-001` has only 18 win / 17 loss, `sub-006` has 120/120 (three gambling blocks), and everyone else has 40/40.
2. **The BIDS `trial_type` labels are wrong for `S 98`–`S100`.** `S 99` is labelled "GAME START" and `S100` "GAME OVER", but the authors' code defines 99 = GAME_OVER and 100+ = game start. `S 98` is labelled "STATUS" but means "enemy lost". **Use the trigger codes.**
3. **40 ms trigger offset.** Photodiode tests showed a reliable 40 ms delay from trigger to screen change (paper, Methods). The authors shift every epoch by 20 samples (40 ms) in their code. We need to apply this too.
4. **Repeated triggers.** Scraping along a wall fires `S 91` many times in a row (same for stars, `S 93`). The authors keep only the first if repeats are < 500 ms apart.
5. **Events overlap.** At ~1.2 events/s, the responses to neighbouring events overlap. This matters for long epochs (the authors use −2 to 2 s).
6. **EOG channels have very large slow drifts**, so plot them on their own scale. VEOG correlates strongly (r ≈ −0.75) with Fp1, so it does contain blinks.
7. **Strong 60 Hz line noise** in the power spectrum.
8. **Subject quirks in the authors' code:** `sub-003` (orig. 603) starts at game code `S101`, `sub-008` (orig. 608) at `S102`, and 608 has channel 55 interpolated. BIDS `sub-xxx` maps to original IDs in `participants.tsv` (601–618, no 614).
9. **The authors' scripts may not be final, and they disagree with the paper in places.** The dataset README says "I can't verify that these were what I used in the final analysis." For example, the code uses a −500 to −300 ms baseline for ERPs while the paper says −200 to 0 ms, and the code uses ADJUST, which the paper never mentions. **Where they disagree, we follow the paper.** (We have the paper PDF locally; it is git-ignored because it's copyrighted. Get it through the university library.)

---

## Pipeline: authors vs ours (the plan from M2)

| Step | Authors (paper Methods; code where the paper is silent) | Ours (MNE-Python) |
|---|---|---|
| Software | MATLAB + EEGLAB 12 (FASTER plugin; `lasso.m` for decoding) | Python: MNE-Python 1.8 (+ scikit-learn for decoding) |
| Channels & reference | Drop EOG, TP9/10, FT9/10 → 60 ch; average ref (CPz recovered) | All 63 + CPz; average ref; EOG kept for ICA |
| Filter | On **epochs**: 0.1 Hz high-pass (FFT) + 20 Hz low-pass | On **continuous** data: 0.1–30 Hz zero-phase FIR |
| 60 Hz | No separate step (20 Hz low-pass) | Zapline (meegkit) |
| Events | Drop repeated wall/star hits < 500 ms; 40 ms shift | Same, plus flag events overlapping within ±500 ms |
| Bad channels | FASTER → interpolation (median 2 channels, range 1–3) | PyPREP (RANSAC) + visual check → interpolation |
| Artefacts | ICA; blink/eye-movement ICs by correlation with VEOG/HEOG, checked by the lead author | Picard ICA on a 1 Hz-filtered copy; ICLabel (automatic) |
| Epochs | −2 to 2 s; bad epochs by FASTER (3.27 % removed on average) | −0.2 to 0.8 s; autoreject |
| Baseline | ERPs: −200 to 0 ms; classifier: −500 to −300 ms | Baseline as a regression covariate instead of subtraction |
| **ERPs** | Mean ERP (0.1–20 Hz) + Morlet wavelet power/ITPC (1–50 Hz, dB vs −300 to −200 ms) | P3 (Pz, 300–500 ms), RewP (FCz); overlap-corrected rERPs |
| **Decoding** | Per subject: LASSO logistic regression on spatiotemporal windows (60 ch × 12 samples = 48 ms at 250 Hz, 50 % overlap, −250 to 750 ms); 60/20/20 train/validation/test split, 50 repeats; weights applied to game epochs ("transfer bias") | Time-resolved shrinkage LDA per sample; train oddball/gamble → apply to game epochs |
| **Statistics** | t-tests (target vs standard, win vs loss; game events vs trial-matched random game "null epochs"), FDR-corrected | Cluster permutation (ERPs); AUC vs permutation null |

Sources: paper section "Materials and methods"; authors' scripts `ExAAx_Preprocess.m` (loading, referencing, ICA), `APPLE_ExAAx` (bad channels/epochs/ICs, at the bottom of that file), `ExAAx_EPOCHED_40Cor.m` and `ODDGAMBLE_EPOCHED_40Cor.m` (ERPs and time-frequency).

---

## Next steps (M3: one subject end-to-end)

- [ ] Preprocess `sub-001` with our pipeline (run-01 and run-02).
- [ ] Extra packages to add to `requirements.txt`: `mne-icalabel`, `pyprep`, `autoreject`, `meegkit`, `scikit-learn`.
- [ ] Build the "null epochs": random gameplay time points, trial-count matched, away from real events.
- [ ] Event handling: remove repeats, apply the 40 ms shift, map codes to names.
- [ ] First ERPs for sub-001: oddball rare vs standard (P3 at Pz), win vs loss (FCz), game events.
- [ ] Sanity check: does the oddball P3 peak at a plausible latency after the 40 ms shift?
- [ ] First decoding attempt: train on oddball rare vs standard, test on game events.
- [ ] M3 slide: updated pipeline table (changes highlighted) + first single-subject result.

Decided: where the authors' code and paper disagree, we follow the paper.

Open questions we raised at M2 (update this list after the meeting):
1. The classifier is trained on lab-task data but tested on game data, which differ overall (the authors did not normalise the game data). How should we handle this shift?
2. Should we use overlap-corrected (regression/deconvolution) ERPs instead of plain averages? (This also affects how we choose the random "null epochs".)

Also decided: we use the trigger numbers, not the BIDS `trial_type` names (see known issue 2).

---

## Working together

- Pull before you start (`git pull`), and commit small, focused changes with clear messages.
- Don't commit data, `.venv/`, or big generated files (`.fif`, derivatives). `.gitignore` handles most of this.
- Write down **why** you chose each parameter (in comments or this README). The course grades the reasoning more than the results.
- Ask course questions in the ILIAS forum.
