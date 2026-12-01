# Team „Beans“: Game-playing EEG replication

**EEG course WS 26/27** · [course milestones](https://www.s-ccs.de/course_EEG/milestones.html) · [project description](https://www.s-ccs.de/course_EEG/semesterproject.html)

**Team:** Bhavika Balapota · Jasdeep Singh · Manmeet Kohli

We re-analyse the EEG data from **Cavanagh & Castellanos (2016)**, *"Identification of canonical neural events during continuous gameplay of an 8-bit style video game"*, NeuroImage 133 ([doi:10.1016/j.neuroimage.2016.02.075](https://doi.org/10.1016/j.neuroimage.2016.02.075)), dataset [OpenNeuro ds003517](https://openneuro.org/datasets/ds003517). We use **MNE-Python** and a pipeline that deliberately differs from the authors', to test whether their result is robust.

---

## Status

| Milestone | What | Status | File |
|---|---|---|---|
| M1 | Paper, dataset, research question | ✅ submitted | `M1_Balapota_Singh_Kholi.pptx` |
| M2 | Authors' vs our pipeline, data loaded, raw-data plot | ✅ ready to submit | `M2_Balapota_Singh_Kholi.pptx` |
| M3 | Pipeline implemented, **one subject** analysed | ✅ ready to submit | `M3_Balapota_Singh_Kohli.pptx` |
| M4 | Pipeline runs on **all subjects** + sanity checks | ⏳ next | – |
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

### Run the pipeline (one subject)
```bash
python pipeline/01_preprocess.py --sub 001   # ~9 min: Zapline, filter, PyPREP (per run), ICA+ICLabel
python pipeline/02_erp.py --sub 001          # ~3 min: events, 150 µV rejection, ERPs, rERPs, stats
python pipeline/03_decoding.py --sub 001     # ~10 min: LDA decoding + transfer to game events
python M3/plot_slide2_figs.py && python M3/make_logo.py
python M3/make_slide.py                      # needs the ILIAS template saved as M3_NAME_NAME_NAME.pptx
```
Sanity checks that justify our choices (each writes `derivatives/sub-001/check_*.json`):
```bash
python pipeline/checks/check_zapline.py          # with vs without Zapline
python pipeline/checks/check_rerp_simulation.py  # can rERPs recover known responses with our event timing?
python pipeline/checks/check_autoreject.py       # why we dropped autoreject
```
All parameters (with a `Decision/Rationale` comment each) are in `pipeline/config.py`.
Each subject gets `derivatives/sub-XXX/`: cleaned data (`*_clean_raw.fif`), ICA (`*_ica.fif`), evoked responses
(`*_erp-ave.fif`), JSON reports (`*_preproc.json`, `*_erp.json`, `*_decoding.json`) and sanity figures in `figures/`.
The scripts stop with an `AssertionError` when a sanity check fails (too many bad channels, 60 Hz left, wrong rank,
above-chance decoding before the stimulus).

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
├── M3_Balapota_Singh_Kohli.pptx  # our M3 submission
├── pipeline/
│   ├── config.py               # ALL parameters + Decision/Rationale comments
│   ├── 01_preprocess.py        # continuous preprocessing (one subject)
│   ├── 02_erp.py               # events, epochs, ERPs, rERPs, statistics
│   ├── 03_decoding.py          # time-resolved LDA + transfer to game events
│   └── checks/                 # ablations / simulations behind our decisions
├── M3/
│   ├── make_slide.py           # fills the M3 ILIAS template (3 slides: pipeline, preprocessing checks, ERPs + decoding)
│   ├── plot_slide2_figs.py     # raw-vs-processed + butterfly figures
│   ├── make_logo.py            # the beans logo
│   └── figures/
├── M2/
│   ├── plot_template_figs.py   # continuous-EEG + PSD figures (sub-001)
│   ├── fill_template.py        # builds the M2 deck from the template
│   ├── figures/
│   └── old_draft/              # first single-slide draft (superseded, ignore)
├── derivatives/                # pipeline outputs (git-ignored, regenerate with the scripts)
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
3. **40 ms trigger offset.** Photodiode tests showed a reliable 40 ms delay from trigger to screen change (paper, Methods). The authors shift every epoch by 20 samples (40 ms) in their code. We apply it too (`TRIGGER_DELAY` in `pipeline/config.py`).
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

## M3 results: sub-001 (first subject, end-to-end)

| Step | Result for sub-001 |
|---|---|
| Line noise | 60 Hz peak on worst channel 12.4 dB → 0.7 dB (Zapline, 6 components) |
| Bad channels | PyPREP per run: FT9, FT10 bad in the lab run (none in the game run) → interpolated |
| ICA | data rank 61 → 61 ICs; ICLabel (p > .80) removed 21: 2 eye, 1 channel noise, 18 muscle. Blink at Fp1: 198 → 18 µV |
| Epochs | fixed 150 µV peak-to-peak: oddball 7 %, gambling 0 %, game 0.3 % dropped |
| Events | 1.23 game events/s; 98 % of missile hits and 91 % of enemy crashes have another event within ±500 ms |
| P3 (Pz, 300–500 ms) | rare − standard = +1.0 µV (37 vs 149 trials), n.s. Small in this subject (also with a minimal pipeline) |
| RewP (FCz, 250–350 ms) | win − loss = +2.2 µV (18 vs 17 trials), expected direction, n.s. |
| Game rERPs (Pz, 300–500 ms) | crash enemy +1.9 µV (plain average) → +0.6 µV (overlap-corrected); crash wall +0.9 → −0.4; missile hit +0.5 → 0.0; null +0.2 |
| Decoding (oddball) | LDA rare vs standard: peak AUC 0.72 at 188 ms, barely above the permutation threshold (0.70); pre-stimulus AUC 0.50 (no leakage) |
| Transfer to game | event vs null AUC (300–500 ms): crash enemy 0.63, crash wall 0.56, missile hit 0.57, **but controls too: ammo 0.59, star 0.54** → mostly "something happened", not "oddball-like". Not interpretable with one subject → M4 |

### Review of our own choices (what we tested, not just assumed)

| Question | Test | Answer |
|---|---|---|
| Does Zapline matter if we low-pass at 30 Hz anyway? | `checks/check_zapline.py`: whole pipeline with vs without Zapline (lab run) | Final P3 almost identical (+1.55 vs +1.59 µV, difference waves r = 0.97). **But without Zapline ICLabel calls 11 of 61 ICs "line noise"** and finds fewer brain ICs (12 vs 15). Keep it: it protects ICA, not the ERP. |
| Is autoreject reliable here? | `checks/check_autoreject.py`: same epochs, 3 random seeds | **No.** Dropped 81 / 0 / 46 of 200 oddball epochs depending only on the seed (thresholds ~23 µV). Replaced by a fixed 150 µV peak-to-peak threshold (deterministic, same for all tasks, close to the authors' 3.3 %). |
| Can rERPs separate overlapping game events (shoot → missile hit 22–490 ms)? | `checks/check_rerp_simulation.py`: known responses planted at the real event times + noise | **Yes.** rERP error 0.05–0.19 µV vs 0.38–0.54 µV for plain averages. The method is valid; *why* the real crash response shrinks so much is still open. |
| How do we normalise the decoding data? | `03_decoding.py` | StandardScaler **inside** the CV pipeline (fit on training folds only, no leakage); equal LDA priors + ROC AUC for the 37/149 imbalance; label-permutation null (max over time). For the game: (A) training scaler vs (B) game z-scored with its own pooled stats (no labels). A vs B differ by ≤ 0.02 AUC: because we compare game events with game null epochs, a mean offset between lab and game cancels completely and scale differences barely matter. The game data does differ (SD ratio game/oddball median 0.59). |
| Bad channels on concatenated runs? | lab run alone vs concatenated | Concatenated data (game = 47 of 61 min) **missed FT9/FT10**. Now detected per run, union interpolated. |
| ICA component count? | rank check | Must equal the data rank (avg ref + interpolation remove dimensions); `rank="info"` gave 64 instead of 63/61 and produced junk ICs. |

**Open questions for the M3 meeting**
1. ICLabel removes 18 "muscle" ICs: too aggressive? (compare ERPs with eye/heart-only removal in M4)
2. The oddball difference wave keeps growing until 0.8 s (left-lateral −, right-posterior +): artefact or a slow wave? Longer epochs needed?
3. Is "game P3 mostly overlap" a plausible reading of the rERP result?

## Next steps (M4: all subjects)

- [ ] Run both scripts for all 17 subjects (`for s in 001 … 017`), collect the JSON reports into one table.
- [ ] Sanity checks across subjects: bad channels, ICs removed, % epochs dropped, ICA topographies, ERPs incl. baseline.
- [ ] Handle sub-002/003/005 (no gambling triggers) → gambling N = 14.
- [ ] Group ERPs and comparison with the authors' Fig. 2/3.
- [ ] Decoding at group level; try the authors' 48 ms windows to raise SNR; gambling classifier → game; keep the star/ammo controls.
- [ ] Check whether removing 20 "muscle" ICs is too aggressive (compare ERPs with only eye/heart removal).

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
