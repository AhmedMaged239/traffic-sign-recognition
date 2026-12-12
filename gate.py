"""Phase 2 (two-hour extension): classes 5 (Stop) and 6 (Uneven road) via a cascade.

The original 5-class T1 model (model.zip) is frozen and used byte-for-byte. A second, small
model, the *gate* (model_phase2.zip), sees all 7 classes and only decides whether an image is
a Stop sign, an Uneven-road sign, or one of the original five:

    image -> gate -> 5 or 6?  yes -> that label
                              no  -> frozen T1 model -> 0..4

So a 0-4 image can only change its prediction if the gate misroutes it to 5/6, which the
track-grouped k-fold in train_gate.py measures directly.

The gate reuses the T1 building blocks: features C, A, B (colour + two interior HOGs) plus
the new pictogram block P (features.pictogram), scale -> PCA -> RBF SVM with the same
fast float64 decision function (inference.svm_decision_function).
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn

from features import stack
from inference import image_blocks, load_model, svm_decision_function

GATE_PATH = Path(__file__).resolve().parent / "model_phase2.zip"
GATE_BLOCKS = ("C", "A", "B", "P")
NEW_CLASSES = (5, 6)
ALL_CLASSES = np.arange(7)
logger = logging.getLogger(__name__)


TRI_BLOCKS = ("A", "B", "P")  # interior HOGs + pictogram: what differs between 3 and 6


class Gate:
    """7-class scale -> PCA -> RBF SVM on GATE_BLOCKS. `predict_images` returns 0-6.

    Optional triangle specialist `tri`: a binary 3-vs-6 SVM on TRI_BLOCKS only. Where the
    7-class SVM says 3 or 6, the specialist's decision value decides: 6 if it is above
    `tri_threshold`, else 3. Its threshold is tuned on out-of-fold scores (train_gate.py),
    which corrects the bias toward the oversampled class 6."""

    def __init__(self, pipeline, blocks=GATE_BLOCKS, tri=None, tri_threshold=0.0):
        self.pipeline, self.blocks = pipeline, tuple(blocks)
        self.tri, self.tri_threshold = tri, float(tri_threshold)

    def decision_blocks(self, blocks):
        return svm_decision_function(self.pipeline, stack(blocks, self.blocks))

    def tri_scores(self, blocks):
        """Specialist decision value (> 0 leans to 6, < 0 to 3)."""
        return self.tri.decision_function(stack(blocks, TRI_BLOCKS))

    def predict_blocks(self, blocks):
        classes = self.pipeline[-1].classes_
        labels = classes[self.decision_blocks(blocks).argmax(axis=1)].astype(np.int64)
        if getattr(self, "tri", None) is not None:
            triangle = np.flatnonzero(np.isin(labels, (3, 6)))
            if len(triangle):
                sub = {n: blocks[n][triangle] for n in TRI_BLOCKS}
                labels[triangle] = np.where(self.tri_scores(sub) > self.tri_threshold, 6, 3)
        return labels

    def predict_images(self, images):
        needed = tuple(dict.fromkeys(self.blocks + (TRI_BLOCKS if getattr(self, "tri", None) is not None else ())))
        return self.predict_blocks(image_blocks(images, needed))


class Cascade:
    """Gate first; where it does not say 5 or 6, the frozen T1 model's 0-4 label."""

    def __init__(self, t1, gate):
        self.t1, self.gate = t1, gate

    def predict_images(self, images):
        base = np.asarray(self.t1.predict_images(images), dtype=np.int64)
        if not np.isin(base, np.arange(5)).all():
            raise ValueError("T1 model must predict 0-4")
        if self.gate is None:
            return base
        routed = self.gate.predict_images(images)
        return np.where(np.isin(routed, NEW_CLASSES), routed, base)


def load_gate(path=GATE_PATH):
    """Load model_phase2.zip with the same checks as model.zip (layout, hash, versions)."""
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["model.joblib", "model.sha256"]:
            raise ValueError("Expected model.joblib and model.sha256")
        data = archive.read("model.joblib")
        digest = archive.read("model.sha256").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Gate payload checksum mismatch")
    payload = joblib.load(io.BytesIO(data))
    if payload.get("format_version") != 1 or payload.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Unsupported gate artifact or scikit-learn version")
    gate = payload["model"]
    if not isinstance(gate, Gate) or not np.array_equal(gate.pipeline[-1].classes_, ALL_CLASSES):
        raise ValueError("Unexpected gate model")
    return gate


def load_cascade():
    """Frozen T1 + gate. If the gate cannot be loaded, warn and predict 0-4 only, so the CSV
    is still valid."""
    t1 = load_model()
    try:
        gate = load_gate()
    except Exception as error:  # noqa: BLE001 - missing or damaged gate: degrade, never crash
        logger.warning("phase 2 gate unavailable (%s); predicting classes 0-4 only", error)
        gate = None
    return Cascade(t1, gate)
