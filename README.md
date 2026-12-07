# Traffic Sign Recognition (T1 Ensemble)

A machine learning pipeline for classifying German Traffic Sign Recognition Benchmark (GTSRB) signs across 5 target classes using custom feature extraction (HOG, LBP, color statistics, local contrast normalization) and a calibrated ensemble classifier.

---

## 1. Setup

Install required dependencies:

```bash
pip install -r requirements.txt
```

---

## 2. File Overview & How to Run

### `predict.py` — Grader / Batch Prediction Entry Point
Generates predictions for a folder of test images and writes them to a CSV.
```bash
python predict.py --input-dir <PATH_TO_IMAGES_DIR> --output-csv predictions.csv
```

### `gradio_app.py` — Interactive Web Interface
Launches a browser-based UI to upload traffic sign images and view real-time class predictions with confidence scores.
```bash
python gradio_app.py
```

### `train.py` — Model Training
Trains the T1 ensemble using track-disjoint holdout validation and exports the serialized model bundle to `model.zip`. The trained `model.zip` (about 96 MB) is committed so `predict.py` works straight from a clone; rebuilding it with this command takes about 1–2 hours. By default it trains on two sets of augmented copies (`--extra-aug-seed 1`), refits each SVM on all tracks after calibration, and adds the digit arbiter for 20 vs 30 km/h (`--digit arbiter`).
```bash
python -m digit_model.fetch_fonts   # once: two OFL fonts for the digit templates (~420 KB)
python train.py --data-dir "Training Set" --output-zip model.zip
```
*Optional flags:*
- `--val-split 0.2`: Validation fraction (default: `0.2`).
- `--k-fold 5`: Run track-grouped K-fold cross-validation (the primary metric; evaluation only unless `--output-zip` is given).
- `--cache-dir .cache`: Cache feature blocks between runs.
- `--digit {arbiter,split,none}`, `--extra-aug-seed {1,none}`: Digit evidence mode and the second set of augmented copies.
- `--eval`: Print training error on the full dataset.

### `test.py` — External & Official Evaluation
Evaluates `model.zip` performance (Accuracy, Macro/Weighted F1, Confusion Matrix).

- **Using official GTSRB test zip files:**
  ```bash
  python test.py --external-images-zip GTSRB_Final_Test_Images.zip --external-labels-zip GTSRB_Final_Test_GT.zip
  ```

- **Using an external test folder (organized into class folders `0/` to `4/`):**
  ```bash
  python test.py --external-dir <PATH_TO_EXTERNAL_DIR>
  ```

---

## 3. Core Modules (Internal Library)

- **`features.py`**: Shared image preprocessing (48×48 resize, local contrast normalization) and feature extractors (HOG blocks, color channels, LBP).
- **`inference.py`**: Model architecture definition, probability calibration, artifact loading from `model.zip`, and prediction pipeline.
- **`augment.py`**: Training-time corruption/jitter copies (imported by `train.py` only).
- **`tta.py`**: Test-time views, used only by `train.py --k-fold --save-oof` for offline analysis (never by `predict.py`).
- **`digit_model/`**: Digit evidence for 20 vs 30 km/h: an SVM on the tens-digit crop (block D) and font-template matching (block N, fonts in `external/digits/raw/fonts/`), combined by a logistic arbiter fitted on calibration tracks (`evidence.py`).
- **`tools/`**: Offline analysis of saved CV outputs (`oof_report.py`, `calib_report.py`, `member_experiment.py`, `error_breakdown.py`).
- **`test/`**: Grader dry run (`run_grader.sh` / `run_grader.bat`), sample images and the CSV checker.

---

## 4. Documents and Notebooks

- **`docs/report.md`**: Final write-up of the model and its evaluation.
- **`docs/plan.md`**: Log of the robustness experiments (kept and rejected, with numbers).
- **`notebooks/`** (research and prototyping; not used by the pipeline):
  - **`lbp.ipynb`**: Local Binary Pattern experiments and parameter tuning.
  - **`nomalization.ipynb`**: Contrast enhancement and color space preprocessing tests.
  - **`pattern.ipynb`**: Visual inspection of extracted feature maps.
  - **`hugging_test.ipynb`**: Experimental deep learning / Vision Transformer tests.

---

## 5. Target Classes

| Class ID | Traffic Sign Description |
|:---:|:---|
| **0** | Speed limit (20 km/h) |
| **1** | Speed limit (30 km/h) |
| **2** | No passing for vehicles over 3.5 metric tons |
| **3** | Right-of-way at the next intersection |
| **4** | Ahead only |
