# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Use the in-repo virtualenv: `.venv/bin/python` (create with `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`). System `python3` has none of the dependencies.
- Version gotchas: `opencv-python` 5.x removed `cv2.HOGDescriptor` (features.py breaks), so it must be `<5`. `model.zip` is built with `scikit-learn==1.6.1`, and `load_model` rejects any other version. Both are pinned in `requirements.txt`. If you retrain with a different sklearn, update that pin in the same commit.
- `requirements.txt` is what the grader installs, so keep it to runtime deps only. Dev tools like ruff go into `.venv` and stay out of it.

## Frozen grader contract (graded submission)

- Don't change the `predict.py` CLI (`--input-dir`, `--output-csv`) or its CSV output (header `file_name,class`, integer labels 0–4).
- Don't change the `model.zip` layout: exactly `model.joblib` + `model.sha256`, with a payload of `{"format_version": 1, "sklearn_version", "model"}`.
- `predict.py` sets `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` and `sys.dont_write_bytecode` **before** importing numpy/cv2/sklearn. Keep that ordering.

## Model artifact

- `model.zip` is committed (the grader runs `predict.py` from a clone) and must stay in sync with the code. Build it with `train.py --output-zip model.zip --cache-dir .cache` (about 1–2 h). After any change to `features.py`, `inference.py` (`SPECS`, `Member`, `Specialist`, `DigitSplit`), `digit_model/` or training logic, retrain and commit the new `model.zip` (see `/retrain`). It is about 96 MB, close to GitHub's 100 MB per-file limit: check the size before committing, and don't commit it more often than needed (each version stays in the history).
- `train.py` defaults: refit after calibration, doubled augmented copies (`--extra-aug-seed 1`) and the digit arbiter (`--digit arbiter`). `--no-augment` turns all three off and reproduces the original T1.
- The digit arbiter (`digit_model/evidence.py`, wrapped by `inference.DigitSplit`) is fitted on calibration-track rows only; its digit SVM may use outside digit data, the main members may not (they train on `Training Set/` only). The font-template block N needs two OFL fonts in `external/digits/raw/fonts/` at training time (`.venv/bin/python -m digit_model.fetch_fonts`, ~420 KB, hash-checked); the rendered templates are stored in the payload, so `predict.py` needs no fonts.
- `load_model` refuses artifacts built with a different scikit-learn version, so retrain after any sklearn upgrade.
- `load_model` also checks the ensemble structure (optional `DigitSplit` wrapper with mode split/arbiter, then Specialist weight 0.3, member ids = `SPECS` order, specialist `SP`). If you change the ensemble, update those checks to match.
- Prediction computes the RBF SVM decision function with matrix products (`inference.svm_decision_function`, ~7x faster than libsvm, same values to ~1e-7). It uses sklearn's private `_ovr_decision_function` and `SVC._gamma`, which is safe only because the sklearn version is pinned and checked by `load_model`. Re-check it against `estimator.decision_function` after any sklearn upgrade.
- Feature block order matters: `stack()` concatenates in `SPECS` order, and `DIMS` in `features.py` must match each extractor's output length.

## Data & evaluation

- `Training Set/`, the GTSRB test zips and `external/` (the full GTSRB training set, used only for analysis) are gitignored. Training files must be named `NNNNN_NNNNN_NNNNN.png` because the middle fields identify the physical-sign track.
- Every split is track-disjoint (`group_holdout`, grouped K-fold). Never split frames of one track across train and validation.
- About 80% of `Training Set/` is GTSRB with synthetic corruptions (occluders, glare, snow specks, haze, pixelation, warps). The other 20% is pixel-identical to the GTSRB originals. Nearly all CV errors are on corrupted images, so judge changes by robustness to corruption.
- Training-time augmentation lives in `augment.py` and is imported by `train.py` only, never by `predict.py`. Copies are built once (`--aug-seed`) and tagged with their source track. `augment.select` filters them by **track**, and `check_track_disjoint` raises if a copy's track is in calibration or validation, so each track and all its copies sit on one side of every split. `--no-augment` reproduces the original T1 (it also turns off the class-balanced calibrator).
- **Primary metric:** pooled OOF weighted-F1 from `train.py --k-fold 5` (try several `--seed`s). Don't benchmark on the official GTSRB test: its images sit measurably closer to training tracks than independent tracks do. `test.py` is a sanity check only.
- `train.py --k-fold` only evaluates; it does the final full fit and writes a zip only if `--output-zip` is given. Without `--k-fold`, `--output-zip` defaults to `model.zip`.
- `--save-scores` (train.py, `tools/member_experiment.py`, `digit_model.train`) saves per-fold pre-refit calibration scores so `tools/calib_report.py` can replay calibrator/arbiter variants offline in seconds; its standard replay must match the in-run OOF score.
- Machine has ~15 GB RAM: run at most 2 heavy training jobs at once. When waiting on a job with `pgrep -f`, anchor the pattern (`^.venv/bin/python train.py ...`) so it doesn't match the waiting shell.
- No unit tests exist.
