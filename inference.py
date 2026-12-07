"""The T1 ensemble, track-disjoint splitting, model loading and prediction.

T1 is a soft vote of four SVM members (M0, M1, M4, M2) followed by a specialist (SP) that
re-splits the 20 km/h / 30 km/h / no-passing probability mass; the shipped model also wraps
it in `DigitSplit`, which re-splits the 20 / 30 mass once more with digit evidence.

model.zip pickles instances of the classes below (and of
`digit_model.evidence.DigitEvidence`), so their names, module and stored attributes must not
change without retraining.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.multiclass import _ovr_decision_function
from threadpoolctl import threadpool_limits

from features import extract_blocks, read_image, stack

MODEL_PATH = Path(__file__).resolve().parent / "model.zip"
VALID_CLASSES = np.arange(5)
# Class given to an image that cannot be decoded: the most frequent training class
# (1 = 2220 of 6960 images), so one bad file costs one row instead of the whole CSV.
FALLBACK_CLASS = 1
IMAGE_EXTENSIONS = {".png", ".ppm", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
logger = logging.getLogger(__name__)

# Feature blocks (see features.py) of each member, in stacking order. The first four
# members are the base soft vote; SP is the specialist for classes 0-2.
SPECS = {
    "M0": ("C", "A", "B"),
    "M1": ("C", "A", "B", "L"),
    "M4": ("C", "A", "B", "U"),
    "M2": ("H", "A", "B"),
    "SP": ("A", "B", "L"),
}
NEEDED_BLOCKS = tuple(dict.fromkeys(n for names in SPECS.values() for n in names))


def group_holdout(y, groups, fraction=0.2, seed=42):
    """Split row indices into (train, held out), holding out about `fraction` of each class's
    tracks. Whole tracks move together because frames of one track are near-duplicates."""
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or groups.shape != y.shape or not 0 < fraction < 1:
        raise ValueError("Invalid labels, groups or holdout fraction")
    for group in np.unique(groups):
        if len(np.unique(y[groups == group])) != 1:
            raise ValueError(f"Mixed labels within track {group}")
    rng = np.random.default_rng(seed)
    held = []
    for label in np.unique(y):
        tracks = np.unique(groups[y == label])
        if len(tracks) < 2:
            raise ValueError(f"Class {label} needs at least two independent tracks")
        # Round up, but always leave at least one track of the class for training.
        count = min(len(tracks) - 1, math.ceil(len(tracks) * fraction))
        held.extend(rng.permutation(tracks)[:count])
    mask = np.isin(groups, held)
    train, valid = np.flatnonzero(~mask), np.flatnonzero(mask)
    if set(groups[train]) & set(groups[valid]):
        raise ValueError("Overlapping tracks")
    return train, valid


class MemorySafeScaler(StandardScaler):
    """StandardScaler whose fit accumulates statistics 512 rows at a time, so fitting on the
    large augmented matrices never allocates a full-size float64 copy."""

    def fit(self, X, y=None, sample_weight=None):
        self._reset()
        chunk = 512
        for start in range(0, len(X), chunk):
            weights = (
                None if sample_weight is None else sample_weight[start : start + chunk]
            )
            self.partial_fit(X[start : start + chunk], sample_weight=weights)
        return self


def image_blocks(images, needed=NEEDED_BLOCKS):
    """Feature blocks `needed` of every image, as {block name: (images, dims) array}."""
    names = tuple(needed)
    rows = [extract_blocks(image, names) for image in images]
    if not rows:
        raise ValueError("At least one image is required")
    return {name: np.stack([row[name] for row in rows]) for name in names}


def svm_decision_function(pipeline, X, chunk=256):
    """`pipeline.decision_function(X)` for a fitted [transforms ->] multiclass RBF SVC with
    decision_function_shape="ovr", computed with matrix products instead of libsvm's per-pair
    kernel loop: same values to ~1e-7, about 7x faster single-threaded. Prediction only;
    training keeps libsvm's scores for the calibrators.

    Relies on SVC internals (`_gamma`, the dual_coef_ layout) and sklearn's private
    `_ovr_decision_function`; safe only because load_model pins the scikit-learn version.
    """
    svc = pipeline[-1]
    if (
        not isinstance(svc, SVC)
        or svc.kernel != "rbf"
        or len(svc.classes_) < 3
        or svc.decision_function_shape != "ovr"
    ):
        return pipeline.decision_function(X)
    support_vectors, dual_coef = svc.support_vectors_, svc.dual_coef_
    intercept, gamma = svc.intercept_, svc._gamma
    support_norms = (support_vectors * support_vectors).sum(axis=1)
    # Support vectors are stored grouped by class: class i owns rows starts[i]:starts[i + 1].
    starts = np.concatenate([[0], np.cumsum(svc.n_support_)])
    n_classes = len(svc.classes_)
    out = []
    for start in range(0, len(X), chunk):
        Z = pipeline[:-1].transform(np.array(X[start : start + chunk], copy=True))
        # RBF kernel from squared distances |z|^2 - 2 z.sv + |sv|^2 (clipped at 0).
        distances = (
            (Z * Z).sum(axis=1)[:, None]
            - 2 * Z @ support_vectors.T
            + support_norms[None, :]
        )
        kernel = np.exp(-gamma * np.maximum(distances, 0))
        # One-vs-one decision values in libsvm's pair order (0,1), (0,2), ..., (1,2), ...
        # For pair (i, j), class i's coefficients sit in dual_coef_ row j - 1 and class j's
        # in row i.
        pairwise, pair = [], 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                rows_i = slice(starts[i], starts[i + 1])
                rows_j = slice(starts[j], starts[j + 1])
                pairwise.append(
                    kernel[:, rows_i] @ dual_coef[j - 1, rows_i]
                    + kernel[:, rows_j] @ dual_coef[i, rows_j]
                    + intercept[pair]
                )
                pair += 1
        pairwise = np.stack(pairwise, axis=1)
        out.append(_ovr_decision_function(pairwise < 0, -pairwise, n_classes))
    return np.concatenate(out)


class Member:
    """One ensemble member: scale -> PCA -> RBF SVM on the stacked blocks `SPECS[model_id]`,
    with a logistic-regression calibrator on the SVM's one-vs-rest scores.

    SP is trained on classes 0-2 only; its probabilities for classes 3-4 are zero.
    """

    COMPONENTS, C = 256, 10  # PCA size and SVM regularisation shared by all members

    def __init__(self, model_id, balanced_calibration=False):
        self.model_id = model_id
        self.blocks = SPECS[model_id]
        self.needed_blocks = set(self.blocks)
        self.balanced_calibration = balanced_calibration

    def _fit_estimator(self, X, y, indices, extra):
        """Scale -> PCA -> RBF SVM on rows `indices` plus the augmented copies in `extra`."""
        training, training_labels = X[indices], y[indices]
        if extra is not None:
            keep = extra.labels < 3 if self.model_id == "SP" else None
            extra_labels = extra.labels if keep is None else extra.labels[keep]
            # Slice only this member's blocks (and SP's classes) before stacking.
            training = np.concatenate(
                [training, stack(extra.stacked(self.blocks, keep), self.blocks)]
            )
            training_labels = np.concatenate([training_labels, extra_labels])
        components = min(self.COMPONENTS, len(training) - 1, training.shape[1])
        if components < 1:
            raise ValueError("Insufficient training samples for PCA")
        svm = SVC(
            C=self.C,
            kernel="rbf",
            gamma="scale",
            probability=False,
            decision_function_shape="ovr",
            random_state=42,
            cache_size=128,
        )
        estimator = Pipeline(
            [
                ("scale", MemorySafeScaler(copy=False)),
                ("pca", PCA(components, svd_solver="randomized", random_state=0)),
                ("clf", svm),
            ]
        )
        return estimator.fit(training, training_labels)

    def fit_blocks(
        self,
        blocks,
        y,
        fit_indices,
        calibration_indices,
        extra=None,
        refit_extra=None,
        refit=False,
    ):
        """Fit on `fit_indices` (+ optional augmented `extra`, an `augment.Augmented` view of
        copies of fitting rows), calibrate on `calibration_indices`. Augmented rows are never
        used for calibration. With `refit`, the SVM is then fitted again on the fitting and
        calibration rows together (+ `refit_extra`, copies of both), keeping the calibrator, so
        the final classifier has seen every available track."""
        if self.model_id == "SP":
            fit_indices = fit_indices[y[fit_indices] < 3]
            calibration_indices = calibration_indices[y[calibration_indices] < 3]
        X = stack(blocks, self.blocks)
        self.estimator = self._fit_estimator(X, y, fit_indices, extra)
        scores = self.estimator.decision_function(X[calibration_indices])
        self.calibrator = LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced" if self.balanced_calibration else None,
        )
        self.calibrator.fit(scores, y[calibration_indices])
        self.classes_ = self.calibrator.classes_
        expected = np.arange(3 if self.model_id == "SP" else 5)
        if not np.array_equal(self.classes_, expected):
            raise ValueError("Missing classes in calibration data")
        # Pre-refit scores of the calibration rows, for offline calibrator experiments
        # (train.py --save-scores). Transient: train.py drops them before packaging.
        self._calibration = (calibration_indices, scores)
        if refit:
            everything = np.sort(np.concatenate([fit_indices, calibration_indices]))
            self.estimator = self._fit_estimator(X, y, everything, refit_extra)
        return self

    def predict_proba_blocks(self, blocks):
        """Calibrated probabilities over all 5 classes (zero for classes the member lacks)."""
        X = stack(blocks, self.blocks)
        probabilities = self.calibrator.predict_proba(
            svm_decision_function(self.estimator, X)
        )
        result = np.zeros((len(X), 5), dtype=np.float64)
        result[:, self.classes_.astype(int)] = probabilities
        return result


class SoftVote:
    """(Weighted) average of the members' probabilities, plus the shared predict helpers
    that the other ensemble classes inherit."""

    def __init__(self, members, weights=None):
        self.members, self.weights = members, weights
        self.needed_blocks = set().union(*(member.needed_blocks for member in members))
        self.classes_ = VALID_CLASSES.copy()

    def predict_proba_blocks(self, blocks):
        return np.average(
            [m.predict_proba_blocks(blocks) for m in self.members],
            axis=0,
            weights=self.weights,
        )

    def predict_blocks(self, blocks):
        return self.predict_proba_blocks(blocks).argmax(axis=1)

    def predict_proba_images(self, images):
        return self.predict_proba_blocks(
            image_blocks(images, sorted(self.needed_blocks))
        )

    def predict_images(self, images):
        return self.predict_proba_images(images).argmax(axis=1)


def specialist_blend(base, specialist, weight, classes=3):
    """Where the base predicts one of the first `classes` labels, re-split that probability
    mass between them using the specialist. Returns a new array.

    The re-split shares are (1 - weight) * the base's own shares + weight * the specialist's;
    the total mass of those classes, and every other column, is unchanged.
    """
    probabilities = np.array(base, dtype=np.float64)
    selected = probabilities.argmax(axis=1) < classes
    mass = probabilities[selected, :classes].sum(axis=1, keepdims=True)
    probabilities[selected, :classes] = mass * (
        (1 - weight) * probabilities[selected, :classes] / np.maximum(mass, 1e-15)
        + weight * np.asarray(specialist)[selected, :classes]
    )
    return probabilities


class Specialist(SoftVote):
    """The T1 graph: `base` (the soft vote) re-split on classes 0-2 by `specialist` (SP)."""

    def __init__(self, base, specialist, weight=0.3):
        self.base, self.specialist, self.weight = base, specialist, weight
        super().__init__([base, specialist])

    def predict_proba_blocks(self, blocks):
        return specialist_blend(
            self.base.predict_proba_blocks(blocks),
            self.specialist.predict_proba_blocks(blocks),
            self.weight,
        )


class DigitSplit(SoftVote):
    """Where `model` predicts 20 or 30 km/h, re-split that probability mass using the digit
    evidence (digit_model/evidence.py). "split" mode blends the evidence's P(20 | 20 or 30) in
    with weight `weight`; "arbiter" mode replaces the split with it (the arbiter already sees
    the model's own 20-vs-30 log-odds)."""

    def __init__(self, model, evidence, weight=0.3):
        self.model, self.evidence, self.weight = model, evidence, weight
        self.members = [model]
        self.needed_blocks = set(model.needed_blocks) | set(evidence.blocks)
        self.classes_ = VALID_CLASSES.copy()

    def predict_proba_blocks(self, blocks):
        probabilities = self.model.predict_proba_blocks(blocks)
        share = self.evidence.share(blocks, probabilities)
        split = np.zeros_like(probabilities)
        split[:, 0], split[:, 1] = share, 1 - share
        weight = 1.0 if self.evidence.mode == "arbiter" else self.weight
        return specialist_blend(probabilities, split, weight, classes=2)

    def predict_proba_images(self, images):
        self.evidence.register()  # blocks D and N must be known before extraction
        return super().predict_proba_images(images)


def _read_payload(model_path):
    """The unpickled {"format_version", "sklearn_version", "model"} dict of a model zip."""
    with zipfile.ZipFile(model_path) as archive:
        if sorted(archive.namelist()) != ["model.joblib", "model.sha256"]:
            raise ValueError("Expected model.joblib and model.sha256")
        data = archive.read("model.joblib")
        digest = archive.read("model.sha256").decode("ascii").strip()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", digest)
        or hashlib.sha256(data).hexdigest() != digest
    ):
        raise ValueError("Model payload checksum mismatch")
    return joblib.load(io.BytesIO(data))


def _check_structure(model):
    """Refuse a model that is not [DigitSplit ->] Specialist(SoftVote(M0, M1, M4, M2), SP)."""
    ensemble = model.model if isinstance(model, DigitSplit) else model
    if isinstance(model, DigitSplit) and (
        model.evidence.mode not in ("split", "arbiter")
        or model.weight != 0.3
        or not hasattr(model.evidence, "share_model")
    ):
        raise ValueError("Unexpected digit evidence")
    if (
        not isinstance(ensemble, Specialist)
        or ensemble.weight != 0.3
        or [m.model_id for m in ensemble.base.members] != list(SPECS)[:4]
        or ensemble.specialist.model_id != "SP"
    ):
        raise ValueError("Unexpected T1 ensemble")


def load_model(model_path=MODEL_PATH):
    """Load trusted joblib only. The embedded hash detects damage, not attackers.

    The model must have been built with this exact scikit-learn version (pickles, and the
    private SVC internals used by svm_decision_function, are not stable across versions).
    """
    payload = _read_payload(model_path)
    if (
        payload.get("format_version") != 1
        or payload.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError(
            "Unsupported artifact or scikit-learn version; retrain locally"
        )
    model = payload["model"]
    _check_structure(model)
    return model


def list_input_images(input_dir):
    """Image files directly inside `input_dir` (by extension, any case), sorted by path."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_predictions(predictions, count):
    """`predictions` as int64, after checking there are `count` integer labels in 0-4."""
    values = np.asarray(predictions)
    if (
        values.shape != (count,)
        or not np.issubdtype(values.dtype, np.integer)
        or not np.isin(values, VALID_CLASSES).all()
    ):
        raise ValueError("Expected integer class labels 0 through 4")
    return values.astype(np.int64, copy=False)


def _read_batch(paths):
    """Decode `paths`; returns the images and their positions in `paths`. Unreadable files
    are logged and skipped (their rows keep FALLBACK_CLASS)."""
    images, readable = [], []
    for index, path in enumerate(paths):
        try:
            images.append(read_image(path))
            readable.append(index)
        # Any decode failure (cv2.error, OSError, ValueError, ...) costs one row.
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "%s: %s; predicting class %d",
                Path(path).name,
                error,
                FALLBACK_CLASS,
            )
    return images, readable


def predict_files(model, files, batch_size=64):
    """Class label of every file in `files` (FALLBACK_CLASS for unreadable ones), predicted
    in batches of `batch_size` images with BLAS/OpenMP limited to one thread."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    labels = np.empty(len(files), dtype=np.int64)
    with threadpool_limits(limits=1):
        for start in range(0, len(files), batch_size):
            batch = files[start : start + batch_size]
            images, readable = _read_batch(batch)
            batch_labels = np.full(len(batch), FALLBACK_CLASS, dtype=np.int64)
            if images:
                batch_labels[readable] = validate_predictions(
                    model.predict_images(images), len(images)
                )
            labels[start : start + len(batch)] = batch_labels
    return labels


def write_predictions(output_csv, files, labels):
    """Write the grader's CSV: header file_name,class, then one row per file in order."""
    labels = validate_predictions(labels, len(files))
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "class"])
        writer.writerows((path.name, int(label)) for path, label in zip(files, labels))


def run_prediction(input_dir, output_csv):
    """Predict every image in `input_dir`, write `output_csv` and return the image count.
    An empty folder gives a header-only CSV without loading the model."""
    files = list_input_images(input_dir)
    labels = (
        predict_files(load_model(), files) if files else np.empty(0, dtype=np.int64)
    )
    write_predictions(output_csv, files, labels)
    return len(files)
