# Training & Prediction Report

Branch `robustness-digit-tta`, 2026-11-20. Commands run (repo root, `.venv`):

```
.venv/bin/python train.py --k-fold 5 --seed 42 --cache-dir .cache    # primary metric (evaluation only)
.venv/bin/python train.py --output-zip model.zip --cache-dir .cache   # final artifact
.venv/bin/python predict.py --input-dir <images> --output-csv pred.csv
```

The defaults are refit after calibration, doubled augmentation copies (`--extra-aug-seed 1`) and the digit arbiter (`--digit arbiter`).

Class ids: 0 = 20 km/h, 1 = 30 km/h, 2 = no passing, 3 = right-of-way, 4 = ahead only (GTSRB ids 0, 1, 10, 11, 35). There are 6960 training images in 232 tracks. The main ensemble trains on `Training Set/` only.

## 1. Before / after: track-disjoint 5-fold CV (primary metric)

All numbers are pooled out-of-fold weighted-F1: each image is predicted by a model that never saw its track.

| Model | Seed 42 | Seed 7 | Seed 123 | Mean | Errors (42/7/123) |
|---|---|---|---|---|---|
| `main` (commit 555b8d5) | 0.9896 | 0.9889 | 0.9899 | 0.9895 | 72 / 77 / 70 |
| + refit on all tracks | 0.9904 | 0.9899 | 0.9909 | 0.9904 | 66 / 70 / 63 |
| + doubled augmentation copies | 0.9913 | 0.9909 | 0.9912 | 0.9911 | 60 / 63 / 61 |
| **+ digit arbiter (this model)** | **0.9922** | **0.9920** | **0.9928** | **0.9923** | **54 / 55 / 50** |

| Class-0 (20 km/h) F1 | Seed 42 | Seed 7 | Seed 123 |
|---|---|---|---|
| `main` | 0.906 | 0.924 | 0.916 |
| this model | 0.930 | 0.935 | 0.948 |

- **Seed 42** is a real end-to-end `train.py --k-fold 5` run.
- **Seeds 7 and 123** were replayed offline from saved per-fold SVM scores (`tools/calib_report.py`). The replay of seed 42 gives exactly the end-to-end result (54 errors).
- **Gate:** every step passed the gate (all 3 seeds better, mean ≥ +0.0005, class-0 F1 not lower). The one exception is doubled copies alone: they lowered class-0 F1 on seed 123 by 0.002, and the arbiter on top recovers it.

### Seed 42 end-to-end run

Every fold printed `overlap with ... tracks: 0`, for the augmented copies and for the digit rows.

| Fold | Accuracy | Weighted F1 |
|---|---|---|
| 1 | 0.9901 | 0.9899 |
| 2 | 0.9844 | 0.9840 |
| 3 | 0.9964 | 0.9964 |
| 4 | 0.9942 | 0.9942 |
| 5 | 0.9964 | 0.9964 |
| **Pooled OOF** | **0.9922** | **0.9922** (macro-F1 0.9820) |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 (20 km/h) | 0.9740 | 0.8905 | 0.9303 | 210 |
| 1 (30 km/h) | 0.9892 | 0.9901 | 0.9896 | 2220 |
| 2 (no passing) | 0.9906 | 0.9975 | 0.9941 | 2010 |
| 3 (right-of-way) | 0.9977 | 0.9985 | 0.9981 | 1320 |
| 4 (ahead only) | 0.9975 | 0.9983 | 0.9979 | 1200 |

Confusion matrix (rows = true, columns = predicted). The `main` counts are in brackets:

```
          p0        p1        p2        p3        p4
true 0   187 (184)  20 (23)    2 (2)     1 (1)     0 (0)
true 1     5 (12) 2198 (2190) 15 (15)    0 (1)     2 (2)
true 2     0 (0)     2 (6)  2005 (2001)  2 (2)     1 (1)
true 3     0 (0)     1 (0)     1 (2)  1318 (1318)  0 (0)
true 4     0 (0)     1 (2)     1 (3)     0 (0)  1198 (1195)
```

- **20/30 km/h:** errors in either direction fell from 35 to 25. 30 → 20 fell from 12 to 5.
- **30 km/h ↔ no passing:** errors fell from 21 to 17, all of it from refit and doubled copies. The arbiter only acts when the top class is 20 or 30, so it does not touch these.
- **What is left:** most remaining errors are on images under 36 px, or the sign interior is fully occluded or smeared.

## 2. What changed

1. **Refit.** Each SVM is calibrated on 20% of the tracks. It is then fitted again on all tracks, and the calibrator is kept.
2. **Doubled copies.** A second full set of corruption and jitter copies (augmentation seed 1) is added to the training data of every member. Copies stay on their source track's side of every split.
3. **Digit arbiter** (`digit_model/evidence.py`, wrapped by `inference.DigitSplit`).
   - It is a logistic regression with 7 inputs:
     - the ensemble's 20-vs-30 log-odds;
     - a digit SVM's 2 / 3 / other scores on the tens-digit crop (HOG, PCA 128, RBF SVM);
     - normalised cross-correlation of that crop with "2" and "3" templates rendered from two free (OFL) fonts.
   - **When it acts:** only when the ensemble's top class is 20 or 30. It then re-splits that probability mass.
   - **How it is fitted:** on the calibration-track 20/30 rows. Every input on those rows comes from models fitted on the other tracks only. The digit SVM is then refitted on all tracks and the arbiter is kept.
   - **Seed 42:** it changed 24 predictions, fixing 15 and breaking 9.
4. **Prediction speed.** `inference.svm_decision_function` computes the RBF SVM decision function with matrix products instead of libsvm's per-pair loop.
   - The values are the same to about 1e-7, and on 2227 test images the predictions CSV is byte-identical.
   - Training still uses libsvm.

Tried and rejected, with every number in `plan.md` §8:
- digit inputs in the member calibrators (no gain on seed 7);
- the digit model's own P(2) blended in at weight 0.3 (worse than the arbiter on 2 of 3 seeds);
- rendered font digits as extra digit-SVM training rows (not better on every seed);
- test-time augmentation, shrunk copies, member re-weighting (all in the earlier session).

## 3. Artifact and prediction

- **`model.zip`:** 96.1 MB, containing exactly `model.joblib` and `model.sha256`, built with scikit-learn 1.6.1. The round-trip `assert_allclose` check passed. The file is gitignored now, so build it locally with the command above (about 1 h 15 min).
- **`predict.py`:** run on 2227 Training Set images (all 5 classes). The header is `file_name,class` and every label is an integer from 0 to 4. Peak memory is 420 MB.

| Model | Wall time, 2227 images |
|---|---|
| `main` model | 18.8 s |
| this model, libsvm decision function | 38.6 s |
| **this model, matrix-product decision function (shipped)** | **9.8 s** |

### Sanity check only: official GTSRB test (`test.py`)

| Model | Accuracy | Errors |
|---|---|---|
| `main` model | 0.9991 | 2 of 2250 (one 30 → no passing, one no passing → 30) |
| this model | 1.0000 | 0 of 2250 |

This is not used to decide anything. Its images sit measurably closer to the training tracks than independent tracks do, so it is far easier than the corrupted CV data.

## 4. Side effects

- **Old model:** the local `model.zip` was overwritten. The previous one (the old holdout-calibrated model from `main`) is saved as `.cache/model-prerefit-backup.zip`.
- **Untracked:** `model.zip` is no longer tracked by git (`.gitignore`, plus `git rm --cached`).
- **Fonts:** the font files are in `external/digits/raw/fonts/` (gitignored). `python -m digit_model.fetch_fonts` downloads them and checks their hashes. They are needed for training only.
