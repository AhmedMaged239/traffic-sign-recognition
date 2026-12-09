# Traffic Sign Recognition (T1 Ensemble)

Classifies German traffic signs (GTSRB) into 5 classes with hand-crafted features (HOG, LBP,
colour statistics) and a calibrated ensemble of RBF SVMs. Classical ML only: no neural
networks.

| Class | Sign |
|:---:|:---|
| 0 | Speed limit (20 km/h) |
| 1 | Speed limit (30 km/h) |
| 2 | No passing for vehicles over 3.5 metric tons |
| 3 | Right-of-way at the next intersection |
| 4 | Ahead only |

## Predict (grader entry point)

```bash
pip install -r req.txt
python predict.py --input-dir <test images folder> --output-csv predictions.csv
```

`predictions.csv` has the header `file_name,class` and one row per image in the folder, sorted
by file name, with an integer class 0-4. Everything it needs is in this repository: the
trained model is `model.zip` (about 70 MB). An unreadable image is logged as a warning and
still gets a row.

To simulate the grader (clone → fresh venv → `pip install -r req.txt` → predict → check the CSV):

```bash
bash test/run_grader.sh        # Windows: test\run_grader.bat
```

## Train

`Training Set/0` … `Training Set/4` (not in git) holds the training images, named
`NNNNN_NNNNN_NNNNN.png`. The middle two fields identify the physical sign ("track"), and every
split keeps a track's frames together.

```bash
python -m digit_model.fetch_fonts                            # once: two OFL fonts (~420 KB)
python train.py --output-zip model.zip --cache-dir .cache    # build model.zip
python train.py --k-fold 5 --seed 42 --cache-dir .cache      # evaluate only (primary metric)
```

The defaults build the shipped model. Each SVM trains on the images plus two sets of
augmented copies (synthetic corruptions and wide jitter). The calibrators are fitted on
held-out tracks, then each SVM is refitted on all tracks. A digit arbiter handles 20 vs
30 km/h, and support vectors are stored as float16. `--no-augment` reproduces the original,
non-augmented T1. Run `python train.py --help` for the other options (`--jobs`,
`--skip-holdout`, `--sv-dtype`, …).

Track-grouped 5-fold weighted-F1 of this configuration: about 0.992.

## Files

| Path | What it is |
|:---|:---|
| `predict.py` | Grader entry point (CLI above). |
| `inference.py` | The ensemble classes, `model.zip` loading and checks, batch prediction, CSV output. |
| `features.py` | 48×48 preprocessing and the feature blocks (HOG, LBP, colour). |
| `digit_model/` | Digit evidence for 20 vs 30 km/h: digit-patch HOG + an SVM (block D), font-template matching (block N), and the arbiter (`evidence.py`). |
| `train.py` | Training, k-fold evaluation and packaging of `model.zip`. |
| `augment.py` | Training-time augmented copies (used by `train.py` only). |
| `model.zip` | The trained model (`model.joblib` + `model.sha256`). |
| `req.txt` | Pinned runtime dependencies (what the grader installs). `requirements.txt` is the same list. |
| `test/` | Grader simulation: sample images, expected labels, CSV checker. |
| `gradio_app.py` | Optional web demo (`pip install gradio && python gradio_app.py`). |
| `notebooks/` | Early research notebooks (LBP, normalisation, feature maps). |
