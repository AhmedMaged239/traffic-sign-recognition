"""Train and evaluate the phase 2 gate (gate.py): python train_gate.py [--k-fold 5] [--output-zip].

Data: `Training Set/0` ... `Training Set/6` (5 = Stop, GTSRB 14; 6 = Uneven road, GTSRB 22).
The frozen T1 model (model.zip) is NOT touched by this script.

Imbalance and the 3-vs-6 look-alike problem are handled here:
  * every image gets corruption + broad-jitter copies (augment.py); class 6 (390 images,
    13 tracks) gets 3 + 3 per image, class 5 gets 2 + 2, the original classes 1 + 1
    (the gate only has to tell them apart from 5/6, the T1 model does the 0-4 split);
  * classes 3 and 6 are also mirrored (both pictograms are left-right symmetric, so the
    flip keeps the label; never applied to digits or the STOP text), and class 6's mirror
    images get their own copies;
  * the SVM uses class_weight="balanced";
  * the gate sees the pictogram block P (features.pictogram) besides C, A and B.
Every copy and mirror keeps its source track, so `augment.select` keeps a track and all its
copies on one side of every split.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from augment import build_augmented, merge, select
from features import stack
from gate import ALL_CLASSES, GATE_BLOCKS, NEW_CLASSES, TRI_BLOCKS, Gate
from inference import MemorySafeScaler, image_blocks
from train import ROOT, load_dataset, track_folds

GATE_CORRUPT = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3}
GATE_JITTER = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3}
FLIP_CLASSES = (3, 6)
FLIP_CORRUPT = {3: 0, 6: 3}  # copies of each mirrored image (the mirror itself is always kept)
FLIP_JITTER = {3: 0, 6: 3}


def build_copies(images, labels, groups):
    started = time.time()
    copies = build_augmented(images, labels, groups, GATE_BLOCKS, seed=0,
                             corrupt_copies=GATE_CORRUPT, jitter_copies=GATE_JITTER)
    rows = np.flatnonzero(np.isin(labels, FLIP_CLASSES))
    mirrored = [images[i][:, ::-1].copy() for i in rows]
    flips = build_augmented(mirrored, labels[rows], groups[rows], GATE_BLOCKS, seed=1,
                            corrupt_copies=FLIP_CORRUPT, jitter_copies=FLIP_JITTER,
                            include_source=True)
    copies = merge(copies, flips)
    print(f"Built {len(copies.rows)} copies in {time.time() - started:.0f}s; per class "
          f"{np.bincount(copies.labels, minlength=7).tolist()}", flush=True)
    return copies


CLASS_WEIGHT = {"cw": "balanced"}  # --no-balance sets None (the copies already rebalance)


def fit_gate(blocks, labels, groups, rows, copies):
    extra = select(copies, set(groups[rows]))
    X = np.concatenate([stack({n: blocks[n][rows] for n in GATE_BLOCKS}, GATE_BLOCKS),
                        stack(extra.stacked(GATE_BLOCKS), GATE_BLOCKS)])
    y = np.concatenate([labels[rows], extra.labels])
    pipeline = Pipeline([
        ("scale", MemorySafeScaler(copy=False)),
        ("pca", PCA(256, svd_solver="randomized", random_state=0)),
        ("clf", SVC(C=10, kernel="rbf", gamma="scale", class_weight=CLASS_WEIGHT["cw"],
                    decision_function_shape="ovr", random_state=42, cache_size=1024)),
    ])
    started = time.time()
    pipeline.fit(X, y)
    print(f"Fitted gate on {len(y)} rows in {time.time() - started:.0f}s", flush=True)
    return Gate(pipeline)


def fit_tri(blocks, labels, groups, rows, copies):
    """Triangle specialist: binary 3-vs-6 RBF SVM on TRI_BLOCKS, fitted on the 3/6 rows of
    `rows` plus their copies and mirrors (no class weights: its threshold is tuned instead)."""
    rows = rows[np.isin(labels[rows], (3, 6))]
    extra = select(copies, set(groups[rows]))
    keep = np.isin(extra.labels, (3, 6))
    X = np.concatenate([stack({n: blocks[n][rows] for n in TRI_BLOCKS}, TRI_BLOCKS),
                        stack(extra.stacked(TRI_BLOCKS, keep), TRI_BLOCKS)])
    y = np.concatenate([labels[rows], extra.labels[keep]])
    pipeline = Pipeline([
        ("scale", MemorySafeScaler(copy=False)),
        ("pca", PCA(128, svd_solver="randomized", random_state=0)),
        ("clf", SVC(C=10, kernel="rbf", gamma="scale", random_state=42, cache_size=1024)),
    ])
    started = time.time()
    pipeline.fit(X, y)
    print(f"Fitted 3-vs-6 specialist on {len(y)} rows in {time.time() - started:.0f}s", flush=True)
    return pipeline


def report(truth, routed):
    """Gate routing quality: what matters is old (0-4) vs 5 vs 6."""
    collapse = lambda v: np.where(np.isin(v, NEW_CLASSES), v, 0)  # 0 = "one of the original 5"
    cm = confusion_matrix(collapse(truth), collapse(routed), labels=[0, 5, 6])
    print("Routing confusion (rows truth, cols gate) for [original 0-4, 5 Stop, 6 Uneven]:")
    print(cm)
    old = ~np.isin(truth, NEW_CLASSES)
    print(f"Original images misrouted to 5/6: {cm[0, 1:].sum()} / {old.sum()} "
          f"({cm[0, 1:].sum() / old.sum():.3%}); by true class: "
          f"{np.bincount(truth[old & np.isin(routed, NEW_CLASSES)], minlength=5).tolist()}")
    print(f"New images sent to the T1 model: {cm[1:, 0].sum()} / {(~old).sum()}; "
          f"6 predicted as 3: {int(((truth == 6) & (routed == 3)).sum())}, "
          f"3 predicted as 6: {int(((truth == 3) & (routed == 6)).sum())}, "
          f"5 predicted as 2: {int(((truth == 5) & (routed == 2)).sum())}")
    print(f"F1 Stop {f1_score(collapse(truth) == 5, collapse(routed) == 5):.4f}  "
          f"F1 Uneven {f1_score(collapse(truth) == 6, collapse(routed) == 6):.4f}", flush=True)
    print("7-class gate report (0-4 rows here are the gate's own guess, not the T1 model's):")
    print(classification_report(truth, routed, labels=ALL_CLASSES, digits=4, zero_division=0))


def package(gate, output_zip):
    svc = gate.pipeline[-1]
    svc.support_vectors_ = np.ascontiguousarray(svc.support_vectors_, dtype=np.float16)
    payload = {"format_version": 1, "sklearn_version": sklearn.__version__, "model": gate}
    stream = io.BytesIO()
    joblib.dump(payload, stream, compress=3)
    data = stream.getvalue()
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("model.joblib", data)
        archive.writestr("model.sha256", hashlib.sha256(data).hexdigest())
    print(f"Saved {output_zip} ({Path(output_zip).stat().st_size / 1e6:.1f} MB)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Training Set")
    parser.add_argument("--k-fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-zip", type=Path, default=None)
    parser.add_argument("--oof-out", type=Path, default=None, help="save OOF decision values (.npz)")
    parser.add_argument("--no-balance", action="store_true", help="SVM without class weights")
    parser.add_argument("--tri", action="store_true", help="add the 3-vs-6 specialist")
    parser.add_argument("--tri-threshold", type=float, default=0.0,
                        help="specialist decision value above which a triangle is class 6")
    args = parser.parse_args(argv)
    if args.no_balance:
        CLASS_WEIGHT["cw"] = None
    with threadpool_limits(limits=2):
        images, labels, _, groups, _ = load_dataset(args.data_dir, classes=7)
        blocks = image_blocks(images, GATE_BLOCKS)
        copies = build_copies(images, labels, groups)
        if args.k_fold:
            truth, routed, scores, oof_rows = [], [], [], []
            for fold, train_rows, valid_rows in track_folds(labels, groups, args.k_fold, args.seed):
                gate = fit_gate(blocks, labels, groups, train_rows, copies)
                if args.tri:
                    gate.tri = fit_tri(blocks, labels, groups, train_rows, copies)
                    gate.tri_threshold = args.tri_threshold
                valid_blocks = {n: blocks[n][valid_rows] for n in set(GATE_BLOCKS + TRI_BLOCKS)}
                truth.append(labels[valid_rows])
                routed.append(gate.predict_blocks(valid_blocks))
                tri = gate.tri_scores(valid_blocks)[:, None] if args.tri else np.zeros((len(valid_rows), 1))
                scores.append(np.hstack([gate.decision_blocks(valid_blocks), tri]))
                oof_rows.append(valid_rows)
                print(f"Fold {fold}:", flush=True)
                report(truth[-1], routed[-1])
            print(f"=== Pooled OOF, {args.k_fold} folds, seed {args.seed} ===")
            report(np.concatenate(truth), np.concatenate(routed))
            if args.oof_out:  # out-of-fold decision values, for tuning the 3-vs-6 margin
                np.savez(args.oof_out, rows=np.concatenate(oof_rows), truth=np.concatenate(truth),
                         scores=np.concatenate(scores), groups=groups[np.concatenate(oof_rows)])
        if args.output_zip:
            everything = np.arange(len(labels))
            gate = fit_gate(blocks, labels, groups, everything, copies)
            if args.tri:
                gate.tri = fit_tri(blocks, labels, groups, everything, copies)
                gate.tri_threshold = args.tri_threshold
            package(gate, args.output_zip)


if __name__ == "__main__":
    main()
