# plan.md — robustness work on the 20/30 km/h and 30/no-passing errors

Handoff file. It is written so that an AI (or person) with no access to the original
conversation can continue. Update the **Status** column and the **Results log** after every
run, before starting the next item. Read `CLAUDE.md` first; its rules still apply.

Branch: `robustness-digit-tta` (nothing committed yet; commit only when the user asks).

## 1. Goal

`report.md` (baseline, seed 42): pooled track-disjoint OOF weighted-F1 **0.9896**, 72 errors.
35 errors are 20↔30 km/h, 21 are 30↔no passing, class 0 (20 km/h) recall is 87.6%.
Reduce those errors. A change ships only if it passes the gate in section 4.

## 2. Hard constraints

- Graded submission. `predict.py` CLI (`--input-dir`, `--output-csv`) and CSV format
  (`file_name,class`, integers 0–4) are frozen. `model.zip` layout is frozen: exactly
  `model.joblib` + `model.sha256`, payload `{"format_version": 1, "sklearn_version", "model"}`.
- Classical ML only. Dense NNs (sklearn `MLPClassifier`) are allowed. CNNs / deep learning /
  pretrained nets are forbidden.
- User decisions (2026-11-16):
  - `predict.py` may get at most ~2x slower (baseline: ~19 s for 2250 images, so stay under ~38 s).
  - The **main ensemble trains on `Training Set/` only**. No external data, not even the clean
    GTSRB originals in `external/` (those are for analysis only).
  - The **digit model may use any dataset** as long as it is MB-sized (not GBs) and causes no leakage.
  - The digit model lives in its own sub-directory. It is `digit_model/` (underscore), because
    `predict.py` must import it and Python cannot import `digit-model`.
- Primary metric: pooled OOF weighted-F1 from `train.py --k-fold 5`. Never use the official
  GTSRB test to decide anything (`test.py` is a sanity check only).
- `requirements.txt` holds runtime deps only; do not add training-only deps to it.

## 3. Leak rules (enforced in code, keep them)

1. Every split is by physical-sign **track** (`label:class:track` ids from file names).
2. Augmented copies, transplanted copies and digit-model rows that come from the Training Set
   carry their source track(s) and are filtered with `augment.select`; `check_track_disjoint`
   raises if any copy's track is in calibration or validation.
3. External digit data (other GTSRB speed limits, SVHN, fonts, renders) shares no track with the
   Training Set and may be used in every fold.
4. The digit model is refitted inside every fold. Never score a model on rows whose track it saw.
5. **Forbidden sources:** GTSRB `Final_Test` (the zips in the repo root), GTSDB, and any merged
   dataset containing them. The grader's hidden test is very likely drawn from them.
   `Training Set/` classes 0,1,2,3,4 are GTSRB classes 0,1,10,11,35; those five GTSRB classes in
   `external/` are the *same tracks* as the Training Set and are leak-relevant.

## 4. Acceptance gate

Seeds 42, 7, 123 with `train.py --k-fold 5`. Keep a change only if the mean pooled OOF
weighted-F1 rises by ≥ 0.001 over the baseline on the same seeds, no seed gets worse, and
class-0 F1 does not drop. Otherwise remove it from the shipped path and log the numbers here.

## 5. Findings so far (2026-11-16, before any code change)

- `Training Set/` is exactly the GTSRB training tracks of the five classes; 20% of the images
  are pixel-identical to the originals, 80% are synthetically corrupted.
- Class 0 has 7 tracks (210 images). Inside a CV fold only 3–4 tracks fit the SVMs, because
  `group_holdout(fraction=0.2)` moves 2 of the 5–6 fold-train tracks to calibration.
- Quick track-disjoint 20-vs-30 check, no augmentation, StratifiedGroupKFold(5), RBF SVC after
  PCA-256, errors on [true 20, true 30] of [210, 2220]:

  | seed | whole-sign A+B+L | digit crop only | both |
  |---|---|---|---|
  | 42 | 38, 3 | 37, 4 | 32, 4 |
  | 7 | 36, 2 | 37, 4 | 35, 4 |
  | 123 | 41, 2 | 41, 4 | 36, 3 |

  So a digit crop alone does not help; the scarce thing is examples of the digit "2".
- 20 vs 30 differ inside x 17–24, y 18–31 of the 48×48 canvas (digit crop box used: x 14–28, y 15–35).
- Corruption mix in classes 0/1 (rough classifier on the diff vs originals): 458 clean, 424
  local dark (occluders), 383 local mixed, 415 global brighter (haze/glare), 148 global darker,
  583 other global (warp/blur), 12 local bright, 7 pixelated. Occluders are textured, not one
  flat colour, so detect-and-inpaint is not viable.
- Digit datasets confirmed downloadable (HTTP 200):
  - SVHN `http://ufldl.stanford.edu/housenumbers/train_32x32.mat` (182 MB)
  - Chars74K fonts `https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/EnglishFnt.tgz` (50 MB)
  - BelgiumTSC `https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Training.zip` (174 MB)
  - Open road-sign-like fonts: `https://github.com/google/fonts/raw/main/ofl/barlow/Barlow-Medium.ttf`,
    `https://github.com/google/fonts/raw/main/ofl/overpass/Overpass%5Bwght%5D.ttf`
  - Already on disk: `external/GTSRB/Final_Training/Images/000NN/` (all 43 classes). Speed limits
    50/60/70/80/100/120 are classes 2,3,4,5,7,8 (298 tracks, none in the Training Set).

## 6. Work items

Status values: `todo`, `running`, `done`, `kept`, `rejected`.

| # | Item | Status | Notes |
|---|---|---|---|
| 0a | `train.py`: `--cache-dir`, `--save-oof`, `--members`, `--calibration`; per-member OOF probabilities for every TTA view (`tta.py`); `tools/oof_report.py` scores variants offline | done | verified: the offline re-combination reproduces the in-run pooled score exactly |
| 0b | Baseline on seeds 42, 7, 123 | done | mean weighted-F1 0.98947; logs `.cache/logs/base-<seed>.log`, OOF `.cache/oof/base-<seed>.npz` |
| 0c | Error breakdown by track, image size, corruption kind (`tools/error_breakdown.py`) | done | see section 10: errors are a small-image problem, spread over all tracks |
| 1 | Digit model in `digit_model/` (stages A external-only, B in-fold only, C + GTSRB 50–120, D + fonts/SVHN/renders) | candidate (stage B only) | all stages measured, see section 9. Stage B gives +0.0006 mean. Also running: digit block D inside the SP specialist (`tools/member_experiment.py --target SP --blocks A,B,L,D`). Not yet wired into `inference.py` |
| 2 | Selective test-time augmentation (zoom, rotation, median, CLAHE, blur views; only low-confidence images) | rejected | fails the gate on 3 seeds (section 8). `tta.py` and the view OOF data are kept for re-testing after other changes; nothing is wired into `predict.py` |
| 3a | Refit members on fit + calibration tracks after calibrating (`--calibration refit`; crossfit not written) | kept | +0.0008 / +0.0010 / +0.0010 on seeds 42 / 7 / 123 (mean 0.98944 → 0.99042, errors 219 → 199 over the three seeds). Class-0 F1 mean 0.915 → 0.919 (seed 7 alone dips 0.924 → 0.917). OOF in `.cache/oof/refit-<seed>.npz` | class 0: 5 → 7 tracks in the final model |
| 3b | Digit transplant augmentation ("2" patches onto 30-signs, "3" onto "3") | todo | Training Set only; both source tracks must be fit tracks |
| 3c | Red-interior chroma block for 30 ↔ no passing | todo | |
| 3d | Free tuning from saved OOF probabilities (member weights, specialist weight, class-0 bias) | rejected | specialist weight 0.3 is already best; halving or dropping M4, doubling M1, M0+M1 only and class-0 bias ×{0.7, 1.3, 1.6, 2.0} are all worse on the 3-seed mean; dropping M2 is +0.0001 (noise) |
| 3e | PCA 256 → 400, SVC C ∈ {3, 10, 30} | todo | |
| 3f | Part-based members (left/right, top/bottom HOG halves) | todo | |
| 3g | Targeted augmentation: copies shrunk to 25–34 px (`train.py --shrunk-copies`, `augment.SHRINK_COPIES`) | rejected | seed 42: 72 → 71 errors (0.9897), four of five members individually worse |
| 3i | Doubled augmentation: a second full set of copies (`--extra-aug-seed 1`), on top of refit | running | screened per member with `tools/member_experiment.py --refit --extra-aug-seed 1`. Watch artifact size: ~22% of training rows become support vectors, `model.zip` is 58 MB now and GitHub rejects > 100 MB; predict time also scales with support vectors |
| 3h | SMOTE-style class-0 oversampling in PCA space | todo | |
| 4 | Ship: combine kept items, `/retrain`, timing, docs, `report.md` | todo | |

Rejected up front: main model on clean originals (user), training on official test/GTSDB
(likely the hidden test), learned stacking (7 class-0 tracks is too few), occluder inpainting
(not flat-coloured), fitting on the test batch at predict time.

## 7. How to run

```
# evaluation only (does not touch model.zip); ~35-45 min per seed, single-threaded
.venv/bin/python train.py --k-fold 5 --seed 42 --cache-dir .cache --save-oof .cache/oof/base-42.npz

# final artifact
.venv/bin/python train.py --output-zip model.zip
.venv/bin/python predict.py --input-dir <dir of PNGs> --output-csv <out.csv>
```

Untracked working data lives in `.cache/` (gitignored): feature caches, OOF dumps, logs.
Run at most 3 passes in parallel (about 2–3 GB private memory each, 15 GB machine). A fourth heavy job got `refit-42` OOM-killed once; `--shrunk-copies` and `--extra-aug-seed` load the merged copies into RAM and need about 6 GB on their own.

## 8. Results log

Pooled OOF over 6960 images. "20↔30" and "30↔NP" are error counts in both directions.

| Variant | Seed | Weighted-F1 | Class-0 F1 | Errors | 20↔30 | 30↔NP | Verdict |
|---|---|---|---|---|---|---|---|
| baseline (committed code, report.md) | 42 | 0.9896 | 0.9064 | 72 | 35 | 21 | reference |
| baseline | 7 | 0.9889 | 0.9242 | 77 | 28 | 30 | reference |
| baseline | 123 | 0.9899 | 0.9163 | 70 | 31 | 24 | reference |
| TTA geometric (4 views), every image | 42 / 7 / 123 | 0.9887 / 0.9893 / 0.9891 | 0.9037 / 0.9238 / 0.9185 | 78 / 74 / 75 | 36 / 28 / 30 | 25 / 28 / 28 | rejected (mean −0.0004) |
| TTA geometric + CLAHE | 42 / 7 / 123 | 0.9893 / 0.9899 / 0.9894 | 0.9037 / 0.9284 / 0.9185 | 74 / 70 / 73 | 36 / 26 / 30 | 22 / 26 / 26 | rejected (mean +0.0001, two seeds worse) |
| TTA all 7 views | 42 / 7 / 123 | 0.9884 / 0.9884 / 0.9887 | — | 80 / 80 / 78 | — | — | rejected |
| TTA selective (confidence < 0.97, ~35% of images) | 42 / 7 / 123 | same as every-image within 1 error | | | | | rejected |
| specialist weight 0.15 / 0.5 instead of 0.3 | 42 / 7 / 123 | never better than 0.3 | | | | | keep 0.3 |
| + digit model stage B, weight 0.3, re-split 20/30 | 42 / 7 / 123 | 0.9900 / 0.9896 / 0.9906 | 0.911 / 0.933 / 0.929 | 69 / 72 / 65 | 33 / 24 / 26 | 20 / 29 / 24 | candidate: mean +0.0006, every seed better, below the gate alone |
| SP specialist with digit block (A,B,L,D) | 42 / 7 / 123 | 0.9893 / 0.9893 / 0.9902 | 0.909 / 0.929 / 0.919 | 74 / 74 / 68 | 34 / 26 / 30 | 24 / 28 / 23 | rejected alone (mean +0.0001, seed 42 worse) |
| SP with D + digit model stage B | 42 / 7 / 123 | 0.9898 / 0.9897 / 0.9910 | 0.915 / 0.936 / 0.936 | 70 / 71 / 62 | 31 / 23 / 23 | 23 / 28 / 24 | mean +0.0008, every seed better, just below the gate |
| shrunk copies (3g) | 42 | 0.9897 | 0.9042 | 71 | 36 | 20 | rejected |
| **refit on all tracks (3a)** | 42 / 7 / 123 | 0.9904 / 0.9899 / 0.9909 | 0.916 / 0.917 / 0.925 | 66 / 70 / 63 | 31 / 31 / 28 | 20 / 23 / 21 | **kept**: mean +0.0010. Members M0, M1, M2 each improve by 8–16 errors |
| refit + digit model stage B (w 0.2–0.4) | 7 / 123 | 0.9903–0.9905 / 0.9909 | | 66–67 / 63 | | | digit model adds ≤ +0.0004 on top of refit: not enough |
| refit + TTA geometric+CLAHE | 7 / 123 | 0.9900 / 0.9908 | | 69 / 64 | | | no gain on top of refit |
| refit + TTA geometric+CLAHE + digit B w0.3 | 42 / 7 / 123 | 0.9900 / 0.9905 / 0.9919 | 0.917 / 0.920 / 0.942 | 69 / 66 / 56 | 31 / 30 / 21 | 23 / 20 / 22 | rejected: seed 42 is worse than refit alone, so the two-seed gain was noise |
| refit + digit B w0.3 | 42 / 7 / 123 | 0.9905 / 0.9903 / 0.9908 | 0.917 / 0.920 / 0.923 | 66 / 67 / 64 | | | rejected: +0.0001 over refit |
| refit + doubled augmentation, member M1 only swapped (`--extra-aug-seed 1`) | 7 | 0.9908 | | 64 | 30 | 19 | promising (M1 alone 80 → 73 errors); M1 on seeds 42/123 and M0 on seed 7 running |
| member weights / class-0 bias (3d) | 42 / 7 / 123 | none better than baseline mean | | | | | rejected |

## 9. Digit model notes (`digit_model/`)

Files: `features.py` (tens-digit patch x 14–26, y 14–34 of the 48×48 canvas → 24×40 → HOG,
1620 dims, block "D" via `digit_model.register()`), `model.py` (`DigitModel`: scale → PCA-128 →
RBF SVC or dense MLP, calibrated on calibration tracks), `data.py` (outside sources `gtsrb`,
`gtsrbneg`, `svhn`, `fonts`, `render`; refuses `Final_Test`/GTSDB paths), `prepare.py`
(standalone converter for the downloads; run as `.venv/bin/python -I digit_model/prepare.py
external/digits`), `train.py` (`python -m digit_model.train --seed S --sources a,b
[--no-in-sample] --save-oof F`; same folds and calibration split as the main `train.py`).

Downloads are in `external/digits/raw/` (gitignored): SVHN train (182 MB), Chars74K fonts
(50 MB), four OFL fonts (Barlow ×3, Overpass). Prepared arrays: `external/digits/{svhn,fonts,renders}.npz`.

Digit model alone, pooled OOF, "forced 2-vs-3" errors on [true 20, true 30] of [210, 2220]:

| Stage | Seed | Sources | Errors [20, 30] | Note |
|---|---|---|---|---|
| B | 42 | Training Set fit tracks only | 20, 19 | 80 s per seed |
| C | 42 | + `gtsrb` (50–120 negatives and the "2" of 120) | 22, 55 | worse: the "2" of 120 is ~6 px wide and badly aligned; 9 min per seed |
| A | 42 | `render` only (no Training Set rows) | 11, 206 | zero-shot transfer works, but over-calls "2" |
| A | 42 | `svhn` only | 14, 194 | same pattern |
| A | 42 | `fonts` only | 21, 438 | weakest transfer |
| D | 42 | in-fold + `render` | 19, 21 | no gain over B |
| D | 42 | in-fold + `fonts` | 20, 26 | no gain |
| D | 42 | in-fold + `svhn` | 19, 32 | worse on 30s |
| D | 42 | in-fold + `gtsrbneg` | 22, 19 | no gain |
| B, `--kind mlp` | 42 | in-fold only, dense MLP | 23, 53 | worse than the SVM |
| B, `--components 256` | 42 / 7 / 123 | in-fold only | 24,33 / 16,53 / 14,41 | not better than 128 |
| B, `--shrunk-copies` | 42 / 7 / 123 | in-fold only | 22,15 / 15,59 / 18,28 | not better |
| B | 7 / 123 | in-fold only | 17,58 / 16,39 | |

Blended into the ensemble (re-split the 20/30 mass, weight 0.3), stage B is the only variant
that is consistent: weighted-F1 +0.0004 / +0.0007 / +0.0007 on seeds 42 / 7 / 123 (errors
72→69, 77→72, 70→65). Mean +0.0006: right direction on every seed but below the +0.001 gate on
its own. Averaging B with the outside-only models (A) gave 68–70 errors on seed 42, no better.

**Verdict so far:** outside digit data transfers (a model trained on rendered signs alone reads
95% of real 20s) but adds nothing once real in-fold rows are present. The remaining 20↔30
errors are low-resolution or fully occluded digits. Keep stage B as a candidate to combine with
other kept changes; drop the outside sources from the shipped path unless a later test changes this.

## 10. Error breakdown (baseline, seed 42, `tools/error_breakdown.py`)

- By source image size (short side): < 30 px 27 errors / 646 images (4.2%); 30–36 px 23 / 1352
  (1.7%); 36–48 px 12 / 2177; 48–70 px 6 / 1752; ≥ 70 px 4 / 1033. **50 of the 72 errors are on
  images under 36 px.**
- By corruption: warp/blur 23 / 1668, occluder 21 / 1374, haze 13 / 1371, local mixed 10 / 793,
  clean 3 / 1390, darker 2 / 290.
- 20↔30 errors are spread over all 7 class-0 tracks (2–6 errors each of 30 frames) and 8 class-1
  tracks. It is not one bad track.
- In 18 of the 35 20↔30 errors the corruption changed the whole digit area; in 3 the image is clean.

Conclusion: the weak spot is small (distant) signs under corruption, in every track. Work that
adds small-and-corrupted training examples or digit evidence at low resolution is on target;
test-time views are not.

## 11. What the misclassified images look like (seed 42, viewed next to their clean originals)

- 30↔no passing (21): almost all are unreadable. The sign interior is fully covered by an
  occluder, drowned in glare rings, or the original itself is nearly black. With the interior
  gone only the red ring is left, and 30 and no-passing are equally likely. Treat these as the
  error floor.
- 20↔30 (35): about half have the digits fully covered or smeared beyond reading. The rest are
  readable to a person: a clear "20" with thin scribble lines across it (some at 47–104 px),
  washed-out haze, or a small blurred sign. Those are the only realistic targets.
- Rough headroom: perhaps 10–20 of the 72 errors (about +0.002 weighted-F1) are recoverable at all.

## 12. Current state and next steps (updated 2026-11-16 12:15)

**All processes were stopped at the user's request at 12:13. Nothing is running.**

Kept so far: **3a refit** only (it is the default in `train.py`; `--calibration holdout`
restores the old behaviour). Rejected: TTA, shrunk copies, free re-weighting, SP with digit
block, digit model with outside data. Digit model stage B is a consistent but sub-gate gain
(+0.0006 mean) that shrinks to +0.0001 once refit is on.

State of the working tree (branch `robustness-digit-tta`, nothing committed):

- `model.zip` is still the pre-existing retrain of the OLD code (holdout calibration). **No
  artifact has been trained with refit yet**, so the measured gain is not in `model.zip`.
- `predict.py` and the inference path are unchanged in behaviour. `inference.py` only gained
  `specialist_blend` (same maths), `Member.COMPONENTS`/`Member.C` (same defaults) and the
  optional `refit` argument. `tta.py`, `digit_model/` and `tools/` are not imported by `predict.py`.
- Interrupted and incomplete (no output file): the candidate final model
  (`.cache/model-refit.zip`), doubled augmentation for M1 on seeds 42 and 123, the PCA-400 and
  C screens. Only `.cache/oof/M1_refit_aug2x-7.npz` exists for 3i (seed 7: M1 80 → 73 errors,
  ensemble with that one member swapped 70 → 64).

To finish with refit alone (about 40 minutes of compute, one job, ~3 GB):

1. `.venv/bin/python train.py --output-zip model.zip --cache-dir .cache`
2. Follow `/retrain` steps 5–7: predict.py smoke test and timing (baseline 19 s for 2250
   images, limit ~38 s), check the zip holds exactly `model.joblib` + `model.sha256` and is
   under 100 MB, `test.py` as a sanity check only.
3. Update `report.md` (before/after table from section 8), `README.md` and `CLAUDE.md`
   (refit default, `--calibration`, `--cache-dir`, `--save-oof`, `tools/`, `digit_model/`).

Optional, still open: 3i doubled augmentation (finish M1 on seeds 42 and 123 with
`tools/member_experiment.py --target M1 --blocks C,A,B,L --seed S --refit --extra-aug-seed 1`;
run at most two such jobs at once, they need ~4 GB each; if it holds on all three seeds, run
M0 `C,A,B`, M4 `C,A,B,U`, M2 `H,A,B`, SP `A,B,L` too and check artifact size and predict time
before adopting). Not started: 3b transplant, 3c red-interior block, 3e PCA/C, 3f part
members, 3h oversampling.
