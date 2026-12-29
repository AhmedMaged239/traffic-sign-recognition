# Traffic sign recognition | GTSRB

This is my fork of [our team’s repository](https://github.com/abdulrhman-dev/traffic_sign_classification). I trained an ensemble of RBF support vector machines for five traffic sign classes. The weighted F1 score was about 0.992 in grouped five-fold cross-validation on those five classes. I added a second model to extend recognition to seven classes.

Start with [feature extraction](features.py), [training](train.py) and [prediction](predict.py). The [seven-class extension](ext7.py) is a separate step.

## Team documentation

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
| 5 | Stop *(phase 2)* |
| 6 | Uneven road *(phase 2)* |

## Predict (grader entry point)

```bash
pip install -r req.txt
python predict.py --input-dir <test images folder> --output-csv predictions.csv
```

`predictions.csv` has the header `file_name,class` and one row per image in the folder, sorted
by file name, with an integer class 0-6. Everything it needs is in this repository: the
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

## Phase 2: Stop (5) and Uneven road (6)

**What changed:** the original 5-class model (`model.zip`) is frozen and unchanged (same
SHA-256 as the phase 1 submission). A second, small model, the *gate* (`model_phase2.zip`,
`gate.py`), runs first:

```
image -> gate (7 classes) -> says 5 or 6?  yes -> 5 / 6
                                           no  -> frozen T1 model -> 0..4
```

**Why:** retraining the whole ensemble on 7 classes would change every 0-4 decision,
including the tuned 20/30 km/h digit arbiter. With the cascade, an original-class image can
only change its label if the gate wrongly calls it 5 or 6, and the track-grouped k-fold below
measures exactly that.

**The two problems in the new data:**

1. *Priority-at-intersection (3) and Uneven road (6) look alike.* In the real GTSRB images
   both are white triangles with a red rim (the PDF's yellow sample is misleading), so
   colour and shape cannot separate them; only the black pictogram differs (a tall
   vertical cross vs wide bumps low in the triangle). New feature block **P**
   (`features.pictogram`): Otsu threshold on the HSV value channel inside the sign isolates
   the black ink (red rim and white field are both bright in V), then a 12x12 occupancy
   map, centroid, spread, aspect ratio, fill, component count and Hu moments. In a quick
   track-disjoint A/B (3 seeds), adding P halved the 3/6 confusions (12 -> 6).
2. *Uneven road is the minority* (390 images, 13 tracks vs 1320 / 44 for class 3).
   Class 6 gets 3 + 3 corruption/jitter copies per image (Stop 2 + 2, the others 1 + 1),
   classes 3 and 6 are also mirrored (both pictograms are left-right symmetric, so the
   label is kept; never done for digits or STOP), and the SVM uses
   `class_weight="balanced"`. Every copy keeps its source track, so it stays on the same
   side of every split.

The gate reuses the T1 recipe: blocks C, A, B (+ P), scale -> PCA(256) -> RBF SVM (C=10), and
the same fast float64 decision function; support vectors are stored as float16.

**Triangle specialist (bias fix).** The first k-fold showed the oversampling over-corrected:
20-28 class-3 images per seed went to class 6, but only 5 the other way. The SVM's
one-vs-rest output is a vote count, so it cannot be nudged smoothly. Instead, when the gate
says 3 or 6, a binary 3-vs-6 RBF SVM on the pictogram blocks only (A, B, P; the same idea as
the T1 model's 0/1/2 specialist) decides, with a decision threshold of **+0.375**. The
threshold was picked on the out-of-fold scores of seed 1 and confirmed on seeds 0 and 2
(it was the best or tied value on all three).

```bash
python train_gate.py --k-fold 5 --seed 0 --tri --tri-threshold 0.375   # evaluate (track-grouped)
python train_gate.py --tri --tri-threshold 0.375 --output-zip model_phase2.zip   # build (~2 min)
```

**Results** (track-grouped 5-fold, out-of-fold, gate + specialist; the T1 model's own 0-4
accuracy is unchanged at about 0.992 weighted F1, because it is the same file):

| Seed | Original images sent to 5/6 | 5/6 sent to T1 | 3→6 | 6→3 | 5→2 | F1 Stop | F1 Uneven |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 9 / 6960 (0.13%) | 28 / 1170 | 6 | 20 | 7 | 0.9936 | 0.9648 |
| 1 | 9 / 6960 (0.13%) | 28 / 1170 | 5 | 17 | 9 | 0.9916 | 0.9688 |
| 2 | 15 / 6960 (0.22%) | 29 / 1170 | 7 | 16 | 9 | 0.9897 | 0.9638 |

Without the specialist (seed 0): 34 original images were sent to 5/6, 28 of them class 3.
The remaining errors are mostly extreme corruptions (near-white glare, big black occluders;
a black occluder also looks like pictogram ink to block P). On the Training Set, the cascade
and the frozen T1 model give the same label on all 6960 class 0-4 images, and `model.zip`
keeps its phase 1 SHA-256 (`5b1d7b59…`).

## Files

| Path | What it is |
|:---|:---|
| `predict.py` | Grader entry point (CLI above). |
| `inference.py` | The ensemble classes, `model.zip` loading and checks, batch prediction, CSV output. |
| `features.py` | 48×48 preprocessing and the feature blocks (HOG, LBP, colour). |
| `digit_model/` | Digit evidence for 20 vs 30 km/h: digit-patch HOG + an SVM (block D), font-template matching (block N), and the arbiter (`evidence.py`). |
| `train.py` | Training, k-fold evaluation and packaging of `model.zip`. |
| `augment.py` | Training-time augmented copies (used by `train.py` only). |
| `model.zip` | The trained 5-class model (`model.joblib` + `model.sha256`), unchanged in phase 2. |
| `gate.py` | Phase 2 gate (classes 5/6) and the cascade used by `predict.py`. |
| `train_gate.py` | Training, k-fold evaluation and packaging of `model_phase2.zip`. |
| `model_phase2.zip` | The trained gate. |
| `req.txt` | Pinned runtime dependencies (what the grader installs). `requirements.txt` is the same list. |
| `test/` | Grader simulation: sample images, expected labels, CSV checker. |
| `gradio_app.py` | Optional web demo (`pip install gradio && python gradio_app.py`). |
| `notebooks/` | Early research notebooks (LBP, normalisation, feature maps). |
