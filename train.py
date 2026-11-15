"""Train T1 with track-disjoint validation and calibration."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from features import read_image
from inference import (MODEL_PATH, NEEDED_BLOCKS, SPECS, Member, SoftVote, Specialist,
                       group_holdout, image_blocks, load_model)

ROOT = Path(__file__).resolve().parent


def pixel_hash(image):
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def load_dataset(directory, require_tracks=True):
    """Fail on bad files or labels; group samples by physical-sign track."""
    directory = Path(directory)
    images, labels, paths, tracks, hashes = [], [], [], [], []

    for label in range(5):
        folder = directory / str(label)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        files = sorted(p for p in folder.iterdir() if p.is_file()
                       and p.suffix.lower() == ".png")
        if not files:
            raise ValueError(f"Empty class directory: {folder}")
        for path in files:
            match = re.fullmatch(r"(\d{5})_(\d{5})_(\d{5})", path.stem)
            if require_tracks and not match:
                raise ValueError(
                    f"Cannot identify physical-sign track: {path}")
            track = f"{label}:{match[1]}:{match[2]}" if match else str(path)
            image = read_image(path)
            images.append(image)
            labels.append(label)
            paths.append(path)
            tracks.append(track)
            hashes.append(pixel_hash(image))
    groups = np.asarray(tracks)
    print(f"Loaded {len(images)} images; class counts {np.bincount(labels).tolist()}; "
          f"{len(set(groups))} groups", flush=True)
    return images, np.asarray(labels), paths, groups, hashes


def slice_blocks(blocks, indices):
    return {name: values[indices] for name, values in blocks.items()}


def fit_t1_ensemble(blocks, labels, groups):
    fit, calibration = group_holdout(labels, groups, fraction=0.2, seed=17)
    members = []
    for model_id in SPECS:
        started = time.time()
        member = Member(model_id).fit_blocks(blocks, labels, fit, calibration)
        members.append(member)
        print(f"Fitted {model_id} in {time.time() - started:.1f}s", flush=True)
    model = Specialist(SoftVote(members[:4]), members[4], weight=0.3)
    model.fit_groups_ = sorted(set(groups[fit]))
    model.calibration_groups_ = sorted(set(groups[calibration]))
    return model


def evaluate_predictions(predictions, labels, title):
    metrics = {"accuracy": float(accuracy_score(labels, predictions)),
               "macro_f1": float(f1_score(labels, predictions, labels=np.arange(5), average="macro", zero_division=0)),
               "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0))}
    print(f"\n{title}: {metrics}", flush=True)
    print(classification_report(labels, predictions,
          labels=np.arange(5), digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):\n",
          confusion_matrix(labels, predictions, labels=np.arange(5)))
    return metrics


def run_k_fold_cv(blocks, labels, groups, k):
    unique, first = np.unique(groups, return_index=True)
    group_labels = labels[first]
    if k < 2 or k > np.bincount(group_labels).min():
        raise ValueError(
            "k must be between 2 and the minimum class track count")
    predictions = np.empty(len(labels), dtype=np.int64)
    splitter = StratifiedKFold(k, shuffle=True, random_state=42)
    for fold, (train_groups, valid_groups) in enumerate(splitter.split(unique, group_labels), 1):
        train = np.flatnonzero(np.isin(groups, unique[train_groups]))
        valid = np.flatnonzero(np.isin(groups, unique[valid_groups]))
        model = fit_t1_ensemble(slice_blocks(
            blocks, train), labels[train], groups[train])
        predictions[valid] = model.predict_blocks(slice_blocks(blocks, valid))
        evaluate_predictions(
            predictions[valid], labels[valid], f"Track-disjoint fold {fold}")
    evaluate_predictions(predictions, labels, "Pooled track-disjoint OOF")


def package_model(model, output_zip):
    payload = {"format_version": 1,
               "sklearn_version": sklearn.__version__, "model": model}
    stream = io.BytesIO()
    joblib.dump(payload, stream, compress=3)
    data = stream.getvalue()
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("model.joblib", data)
        archive.writestr("model.sha256", hashlib.sha256(data).hexdigest())
    print(
        f"Saved {output_zip}; archive SHA256={hashlib.sha256(output_zip.read_bytes()).hexdigest()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Training Set")
    parser.add_argument("--output-zip", type=Path, default=MODEL_PATH)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--k-fold", nargs="?", const=5, type=int, default=0)
    parser.add_argument("--eval", "--train-error",
                        dest="show_train_error", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.val_split < 0.5:
        parser.error("--val-split must be greater than zero and less than 0.5")
    if args.k_fold != 0 and args.k_fold < 2:
        parser.error("--k-fold must be at least 2")
    with threadpool_limits(limits=1):
        images, labels, _, groups, hashes = load_dataset(args.data_dir)
        blocks = image_blocks(images, NEEDED_BLOCKS)
        del images
        if args.k_fold:
            run_k_fold_cv(blocks, labels, groups, args.k_fold)
        else:
            train, valid = group_holdout(labels, groups, args.val_split)
            model = fit_t1_ensemble(slice_blocks(
                blocks, train), labels[train], groups[train])
            fit = train[np.isin(groups[train], model.fit_groups_)]
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, fit)), labels[fit], "Fitting-track performance")
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, valid)), labels[valid], "Track-disjoint validation")
        model = fit_t1_ensemble(blocks, labels, groups)
        model.training_hashes_ = sorted(set(hashes))
        if args.show_train_error:
            evaluate_predictions(model.predict_blocks(
                blocks), labels, "All development data (includes calibration; NOT a test)")
        package_model(model, args.output_zip)
        restored = load_model(args.output_zip)
        sample = slice_blocks(blocks, np.arange(min(64, len(labels))))
        np.testing.assert_allclose(model.predict_proba_blocks(
            sample), restored.predict_proba_blocks(sample), atol=1e-12, rtol=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
