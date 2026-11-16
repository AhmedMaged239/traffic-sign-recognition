---
name: retrain
description: Retrain the T1 ensemble, verify it with track-grouped k-fold CV (the primary metric) and via predict.py, and stage the new model.zip. Use after any change to features.py, inference.py, augment.py, train.py, or a scikit-learn upgrade, so the committed model.zip matches the code.
---

Retrain and verify `model.zip`. Run from the repo root. Optional extra args for `train.py`: $ARGUMENTS

1. **Environment.** If `.venv/bin/python` is missing, run `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Record the sklearn version: `.venv/bin/python -c "import sklearn; print(sklearn.__version__)"`.

2. **Preconditions.** `Training Set/0` … `Training Set/4` must exist. They're gitignored, so if they're missing, stop and tell the user.

3. **Primary metric: k-fold CV.** This is slow (about 30 minutes per seed with augmentation), so run it in the background. Without `--output-zip` it only evaluates and doesn't touch `model.zip`:
   `.venv/bin/python train.py --k-fold 5 --seed 42 $ARGUMENTS`
   Every fold must print `overlap with ... tracks: 0` (it raises otherwise).
   Read the `Pooled track-disjoint OOF (seed 42)` weighted-F1 and compare it with the value recorded for the current model in the last commit message. If it drops by more than 0.002 (about 4× the seed spread), flag it and don't stage the model without the user's OK.

4. **Train the artifact.** Run
   `.venv/bin/python train.py --output-zip model.zip $ARGUMENTS`
   If the round-trip `assert_allclose` at the end fails, the artifact is broken. Stop and report.

5. **Grader smoke test.** Copy a few images from `Training Set/*/` into the scratchpad and run
   `.venv/bin/python predict.py --input-dir <dir> --output-csv <scratch>/predictions.csv`
   Check the header is `file_name,class` and every label is an integer 0–4. Time it against the previous model.

6. **Optional sanity check only.** `test.py` with the official GTSRB zips. Don't use it to decide anything: its images are measurably closer to the training tracks than independent signs would be.

7. **Stage.** Check that `model.zip` contains exactly `model.joblib` and `model.sha256`, then `git add model.zip`. Commit only if the user asked for it, and put the sklearn version and the k-fold weighted-F1 in the message.

Finish with a short report: the k-fold weighted-F1 before/after, sklearn version, prediction runtime, and whether `model.zip` is staged.
