"""Evaluate T1 traffic sign classifier on external test sets."""

from __future__ import annotations

import argparse
import csv
import io
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from threadpoolctl import threadpool_limits

from features import read_image
from inference import MODEL_PATH, load_model, predict_files
from train import load_dataset

ROOT = Path(__file__).resolve().parent


def evaluate_predictions(predictions, labels, title="Evaluation"):
    """Compute and display accuracy, macro/weighted F1, report, and confusion matrix."""
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=np.arange(5),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
    }
    print(f"\n{title}: {metrics}", flush=True)
    print(
        classification_report(
            labels, predictions, labels=np.arange(5), digits=4, zero_division=0
        )
    )
    print(
        "Confusion matrix (rows=true, columns=predicted):\n",
        confusion_matrix(labels, predictions, labels=np.arange(5)),
    )
    return metrics


def evaluate_external(model, directory):
    """Evaluate a trained model on an external directory organized by class (0..4)."""
    if isinstance(model, (str, Path)):
        model = load_model(model)
    images, labels, paths, _, hashes = load_dataset(directory, require_tracks=False)
    if len(set(hashes)) != len(hashes):
        raise ValueError("External test contains duplicate images")
    training_hashes = getattr(model, "training_hashes_", None)
    if training_hashes and (set(hashes) & set(training_hashes)):
        raise ValueError("External test overlaps the development dataset")
    del images
    predictions = predict_files(model, paths)
    metrics = evaluate_predictions(
        predictions, labels, "Independent test; no fitting or tuning"
    )
    for correct in (True, False):
        indices = np.flatnonzero((predictions == labels) == correct)[:5]
        print("Correct examples" if correct else "Incorrect examples")
        for index in indices:
            print(
                f"  {paths[index].name}: true={labels[index]} predicted={predictions[index]}"
            )
    return metrics


def evaluate_official_test(model, images_zip, labels_zip):
    """Losslessly convert the five relevant official test classes in temporary storage and evaluate."""
    if isinstance(model, (str, Path)):
        model = load_model(model)
    mapping = {0: 0, 1: 1, 10: 2, 11: 3, 35: 4}
    with zipfile.ZipFile(labels_zip) as archive:
        rows = csv.DictReader(
            io.StringIO(archive.read("GT-final_test.csv").decode()), delimiter=";"
        )
        selected = [row for row in rows if int(row["ClassId"]) in mapping]
    with tempfile.TemporaryDirectory(prefix="traffic_sign_test_") as directory:
        root = Path(directory)
        for label in range(5):
            (root / str(label)).mkdir()
        with zipfile.ZipFile(images_zip) as archive:
            for row in selected:
                filename = Path(row["Filename"]).name
                data = archive.read(f"GTSRB/Final_Test/Images/{filename}")
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Unreadable external image: {filename}")
                target = (
                    root
                    / str(mapping[int(row["ClassId"])])
                    / f"{Path(filename).stem}.png"
                )
                if target.exists() or not cv2.imwrite(str(target), image):
                    raise ValueError(
                        f"Duplicate or unwritable external image: {filename}"
                    )
                if not np.array_equal(read_image(target), image):
                    raise ValueError("External image conversion was not lossless")
        return evaluate_external(model, root)


# Aliases kept for callers that import these names.
test_external = evaluate_external
test_official = evaluate_official_test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate traffic sign model on external test data."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Path to model zip (default: model.zip)",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        help="Folder containing external test classes (0..4)",
    )
    parser.add_argument(
        "--external-images-zip", type=Path, help="Official GTSRB test images zip"
    )
    parser.add_argument(
        "--external-labels-zip", type=Path, help="Official GTSRB test labels zip"
    )
    args = parser.parse_args(argv)

    official = args.external_images_zip is not None
    if official != (args.external_labels_zip is not None):
        parser.error(
            "Both official test ZIP paths (--external-images-zip and --external-labels-zip) are required"
        )
    if official and args.external_dir is not None:
        parser.error("Use official ZIPs or --external-dir, not both")
    if not (official or args.external_dir is not None):
        parser.error("Provide either --external-dir or both official test ZIPs")

    with threadpool_limits(limits=1):
        model = load_model(args.model_path)
        if official:
            evaluate_official_test(
                model, args.external_images_zip, args.external_labels_zip
            )
        else:
            evaluate_external(model, args.external_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
