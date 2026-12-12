# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Use the in-repo virtualenv: `.venv/bin/python` (create with `python3 -m venv .venv && .venv/bin/pip install -r req.txt`). System `python3` has none of the dependencies.
- Version gotchas: `opencv-python` 5.x removed `cv2.HOGDescriptor` (features.py breaks), so it must be `<5`. `model.zip` is built with `scikit-learn==1.6.1`, and `load_model` rejects any other version. Both are pinned in `req.txt`. If you retrain with a different sklearn, update that pin in the same commit.
- `req.txt` is what the grader installs (never delete or rename it), so keep it to pinned runtime deps only. `requirements.txt` must stay an identical copy. Dev tools like ruff and the demo's gradio go into `.venv` and stay out of both.

## Frozen grader contract (graded submission)

- Don't change the `predict.py` CLI (`--input-dir`, `--output-csv`) or its CSV output (header `file_name,class`, integer labels 0–4).
- Don't change the `model.zip` layout: exactly `model.joblib` + `model.sha256`, with a payload of `{"format_version": 1, "sklearn_version", "model"}`.
- `predict.py` sets `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` and `sys.dont_write_bytecode` **before** importing numpy/cv2/sklearn. Keep that ordering.

## Phase 2 (classes 5 Stop, 6 Uneven road)

- `model.zip` (the 5-class T1 model) is frozen for phase 2: don't rebuild it for 5/6. `predict.py` runs `gate.Cascade`: the gate (`model_phase2.zip`, `gate.py`) outputs 5/6, otherwise the T1 label 0-4 is used. If the gate fails to load, it falls back to 0-4 with a warning.
- Build the gate with `train_gate.py --tri --tri-threshold 0.375 --output-zip model_phase2.zip` (~2 min); evaluate with `--k-fold 5 --seed N --tri --oof-out runs/x.npz`. It reads `Training Set/0..6`; `train.py` still reads only 0-4 (`load_dataset(classes=5)`).
- `augment.build_augmented`'s new count/flip parameters default to the T1 behaviour, and feature block P is only used by the gate, so a T1 rebuild is unchanged.

## Model artifact

- `model.zip` is committed (the grader runs `predict.py` from a clone) and must stay in sync with the code. Build it with `train.py --output-zip model.zip --cache-dir .cache` (about 25 min on this machine with `--jobs 1 --svm-cache-mb 1024`; `--jobs 2` is faster but peaks near 10 GB). After any change to `features.py`, `inference.py` (`SPECS`, `Member`, `Specialist`, `DigitSplit`), `digit_model/`, `augment.py` or training logic, retrain and commit the new `model.zip` (see `/retrain`). It is about 70 MB with float16 support vectors; float32 would be about 109 MB, over GitHub's 100 MB per-file limit, so keep `--sv-dtype float16` (the default). Don't commit it more often than needed (each version stays in the history).
- `train.py` defaults build the shipped "robust" model: refit after calibration, two full sets of augmented copies (seeds 0 and 1), wide `broad` jitter copies for classes 1-4 (class 0 keeps the mild `jitter`), the digit arbiter, float16 support vectors. `--no-augment` turns augmentation, refit and the arbiter off and reproduces the original T1.
- The digit arbiter (`digit_model/evidence.py`, wrapped by `inference.DigitSplit`) is fitted on calibration-track rows only; it and the members train on `Training Set/` only. The font-template block N needs two OFL fonts in `external/digits/raw/fonts/` at training time (`.venv/bin/python -m digit_model.fetch_fonts`, ~420 KB, hash-checked); the rendered templates are stored in the payload, so `predict.py` needs no fonts.
- `load_model` refuses artifacts built with a different scikit-learn version, so retrain after any sklearn upgrade.
- `load_model` also checks the ensemble structure (optional `DigitSplit` wrapper with mode split/arbiter, then Specialist weight 0.3, member ids = `SPECS` order, specialist `SP`). If you change the ensemble, update those checks to match.
- Prediction computes the RBF SVM decision function with matrix products in float64 (`inference.svm_decision_function`, ~7x faster than libsvm, same values to ~1e-7); it is also what makes float16/float32 stored support vectors usable. It uses sklearn's private `_ovr_decision_function` and `SVC._gamma`, which is safe only because the sklearn version is pinned and checked by `load_model`. Re-check it against `estimator.decision_function` (on a float64 model) after any sklearn upgrade.
- Feature block order matters: `stack()` concatenates in `SPECS` order, and `DIMS` in `features.py` must match each extractor's output length.
- To check that a code change left the model unchanged, build before and after with the same command and compare both zips' `predict_proba_images` on the Training Set images (labels identical, max probability difference ~1e-6 or less).

## Data & evaluation

- `Training Set/`, the GTSRB test zips and `external/` (the full GTSRB training set, used only for analysis) are gitignored. Training files must be named `NNNNN_NNNNN_NNNNN.png` because the middle fields identify the physical-sign track.
- Every split is track-disjoint (`group_holdout`, grouped K-fold). Never split frames of one track across train and validation.
- About 80% of `Training Set/` is GTSRB with synthetic corruptions (occluders, glare, snow specks, haze, pixelation, warps). The other 20% is pixel-identical to the GTSRB originals. Nearly all CV errors are on corrupted images, so judge changes by robustness to corruption.
- Training-time augmentation lives in `augment.py` and is imported by `train.py` only, never by `predict.py`. Copies are built once per seed (`train.AUG_SEEDS`) and tagged with their source track. `augment.select` filters them by **track**, and `check_track_disjoint` raises if a copy's track is in calibration or validation, so each track and all its copies sit on one side of every split. `--no-augment` reproduces the original T1 (it also turns off the class-balanced calibrator).
- **Primary metric:** pooled OOF weighted-F1 from `train.py --k-fold 5` (try several `--seed`s). Don't benchmark on the official GTSRB test: its images sit measurably closer to training tracks than independent tracks do.
- `train.py --k-fold` only evaluates; it does the final full fit and writes a zip only if `--output-zip` is given. Without `--k-fold`, `--output-zip` defaults to `model.zip`.
- Machine has ~15 GB RAM: run at most 2 heavy training jobs at once. When waiting on a job with `pgrep -f`, anchor the pattern (`^.venv/bin/python train.py ...`) so it doesn't match the waiting shell.
- No unit tests exist.
