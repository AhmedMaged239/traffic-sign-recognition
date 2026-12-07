"""Outside training data for the digit model (never used by the main ensemble).

Each loader returns {"features", "labels"} with digit labels 0 = "2", 1 = "3", 2 = other.
None of these sources shares a physical-sign track with `Training Set/`, so they can be used
in every cross-validation fold. Sources that could overlap the grader's hidden test are refused.
"""

from pathlib import Path

import cv2
import numpy as np

from augment import corrupt, jitter
from digit_model.features import MIDDLE_BOX, TENS_BOX, patch_features, patch_from_sign
from digit_model.model import OTHER, THREE, TWO
from features import read_image, resize

FORBIDDEN = ("final_test", "gtsdb", "fullijcnn")
# GTSRB class id -> speed limit. Classes 0, 1, 10, 11, 35 are the Training Set's own tracks
# and are deliberately absent here.
OTHER_LIMITS = {2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}


def refuse_forbidden(path):
    """`path` as a Path, unless it names a dataset that may contain the hidden test."""
    if any(word in str(path).lower() for word in FORBIDDEN):
        raise ValueError(f"Refusing a source that may overlap the hidden test: {path}")
    return Path(path)


def variants(image, copies, rng):
    """The image plus `copies` training-time variants (alternating corruption and jitter)."""
    out = [image]
    for index in range(copies):
        out.append(corrupt(image, rng) if index % 2 == 0 else jitter(image, rng))
    return out


def gtsrb_other_limits(root, frames_per_track=10, copies=2, seed=0):
    """Tens-digit patches of 50-120 km/h signs as "other", and the 2 inside 120 as "2"."""
    images_root = refuse_forbidden(Path(root) / "GTSRB" / "Final_Training" / "Images")
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for class_id in OTHER_LIMITS:
        folder = images_root / f"{class_id:05d}"
        files = sorted(folder.glob("*.ppm"))
        if not files:
            raise FileNotFoundError(f"No GTSRB images in {folder}")
        tracks = {}
        for path in files:
            tracks.setdefault(path.stem.split("_")[0], []).append(path)
        for frames in tracks.values():
            chosen = np.unique(
                np.linspace(0, len(frames) - 1, frames_per_track).astype(int)
            )
            for index in chosen:
                for image in variants(read_image(frames[index]), copies, rng):
                    canvas = resize(image)
                    features.append(patch_features(patch_from_sign(canvas, TENS_BOX)))
                    labels.append(OTHER)
                    if class_id == 8:
                        features.append(
                            patch_features(patch_from_sign(canvas, MIDDLE_BOX))
                        )
                        labels.append(TWO)
    return {"features": np.asarray(features, np.float32), "labels": np.asarray(labels)}


def degrade(patch, rng):
    """Make a clean glyph patch look like a small, blurred, unevenly lit sign crop."""
    out = patch.astype(np.float32)
    scale = rng.uniform(0.3, 1.0)  # lose resolution, as on distant signs
    small = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = cv2.resize(
        small, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_CUBIC
    )
    out = out * rng.uniform(0.4, 1.1) + rng.uniform(-20, 40)
    out = out + rng.normal(0, rng.uniform(0, 8), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def glyph_rows(root, name, copies=2, seed=0):
    """Rows from prepared single-digit patches (see prepare.py): 2 -> "2", 3 -> "3", rest other."""
    data = np.load(refuse_forbidden(Path(root) / "digits" / f"{name}.npz"))
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for patch, digit in zip(data["patches"], data["digits"]):
        label = {2: TWO, 3: THREE}.get(int(digit), OTHER)
        if (
            label == OTHER and rng.random() > 0.25
        ):  # eight "other" digits: keep a quarter
            continue
        for _ in range(copies):
            features.append(patch_features(degrade(patch, rng)))
            labels.append(label)
    return {"features": np.asarray(features, np.float32), "labels": np.asarray(labels)}


def rendered_signs(root, copies=3, seed=0):
    """Synthetic 20/30/other speed-limit signs, shrunk to real-sign sizes and corrupted."""
    data = np.load(refuse_forbidden(Path(root) / "digits" / "renders.npz"))
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for image, limit in zip(data["images"], data["limits"]):
        side = int(rng.uniform(26, 64))
        small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        for variant in variants(small, copies, rng):
            features.append(patch_features(patch_from_sign(resize(variant), TENS_BOX)))
            labels.append({20: TWO, 30: THREE}.get(int(limit), OTHER))
    return {"features": np.asarray(features, np.float32), "labels": np.asarray(labels)}


def gtsrb_negatives(root):
    """Only the "other" rows of gtsrb_other_limits (no 2 taken from 120 signs)."""
    rows = gtsrb_other_limits(root)
    keep = rows["labels"] == OTHER
    return {"features": rows["features"][keep], "labels": rows["labels"][keep]}


SOURCES = {
    "gtsrb": gtsrb_other_limits,
    "gtsrbneg": gtsrb_negatives,
    "svhn": lambda root: glyph_rows(root, "svhn"),
    "fonts": lambda root: glyph_rows(root, "fonts"),
    "render": rendered_signs,
}
