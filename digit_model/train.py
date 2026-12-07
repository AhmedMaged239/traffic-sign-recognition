"""Train/evaluate the digit model alone:  python -m digit_model.train --k-fold 5 --seed 42

Uses exactly the track folds and calibration split of the main train.py, so its out-of-fold
probabilities can be combined with the main members' saved OOF probabilities.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

import digit_model
from augment import Augmented, build_augmented, merge, select
from digit_model.data import SOURCES
from digit_model.model import OTHER, DigitModel, digit_labels
from inference import group_holdout, image_blocks
from train import (
    ROOT,
    cached_arrays,
    check_track_disjoint,
    digest,
    load_dataset,
    source_bytes,
    track_folds,
)

EXTERNAL = ROOT / "external"
FONT_DIR = EXTERNAL / "digits" / "raw" / "fonts"
DIGIT_CODE = ("digit_model/features.py",)


def load_ncc_block(images, hashes, cache_dir):
    """Block "N" (font-template matching) for every Training Set image. No fitting involved."""
    from digit_model.templates import FONTS, build_templates

    templates = build_templates(FONT_DIR)
    digit_model.register(templates)
    key = digest(
        source_bytes(*DIGIT_CODE, "digit_model/templates.py"),
        *[(FONT_DIR / name).read_bytes() for name in FONTS],
        *hashes,
    )
    blocks = cached_arrays(
        cache_dir, "orig_N", key, lambda: image_blocks(images, ("N",))
    )
    return blocks["N"], templates


def load_digit_blocks(
    images, labels, groups, hashes, cache_dir, aug_seed=0, shrunk=False
):
    """Block "D" for every Training Set image and for its augmented copies (same copies as the
    main model's: the augmentation random stream does not depend on which blocks are extracted)."""
    digit_model.register()
    key = digest(source_bytes(*DIGIT_CODE), *hashes)
    originals = cached_arrays(
        cache_dir, "orig_D", key, lambda: image_blocks(images, ("D",))
    )["D"]

    def load_copies(name, shrunk_set):
        def build_copies():
            built = build_augmented(
                images, labels, groups, ("D",), seed=aug_seed, shrunk=shrunk_set
            )
            return {**built.blocks, "_labels": built.labels, "_groups": built.groups}

        copies = dict(
            cached_arrays(
                cache_dir,
                name,
                digest(key, source_bytes("augment.py"), aug_seed),
                build_copies,
            )
        )
        copy_labels, copy_groups = (
            np.asarray(copies.pop(k)) for k in ("_labels", "_groups")
        )
        return Augmented(copies, np.arange(len(copy_labels)), copy_labels, copy_groups)

    augmented = load_copies("aug_D", False)
    if shrunk:
        augmented = merge(augmented, load_copies("shrunk_D", True))
    return originals, augmented


def load_external(names, cache_dir):
    """Outside rows per source name; cached because they are the same for every fold."""
    loaded = {}
    for name in names:
        key = digest(
            source_bytes(*DIGIT_CODE, "digit_model/data.py", "augment.py"), name
        )
        loaded[name] = cached_arrays(
            cache_dir, f"digits_{name}", key, lambda name=name: SOURCES[name](EXTERNAL)
        )
        counts = np.bincount(np.asarray(loaded[name]["labels"]), minlength=3).tolist()
        print(f"External source {name}: {counts} rows of [2, 3, other]", flush=True)
    return loaded


def training_rows(D, labels, groups, fit, augmented, external, in_sample=True):
    """Rows the digit model may fit on. Training Set rows and copies come from fitting tracks
    only; copies are kept for 20/30 signs (the hard classes) and dropped for the rest."""
    parts, targets = [], []
    if in_sample:
        parts.append(D[fit])
        targets.append(digit_labels(labels[fit]))
        extra = select(augmented, set(groups[fit]))
        if extra is not None:
            keep = extra.labels < OTHER
            parts.append(extra.stacked(("D",), keep)["D"])
            targets.append(digit_labels(extra.labels[keep]))
    for rows in external.values():
        parts.append(np.asarray(rows["features"]))
        targets.append(np.asarray(rows["labels"]))
    return np.concatenate(parts).astype(np.float32), np.concatenate(targets)


def report(probabilities, labels, title):
    """Print the 2/3/other confusion matrix and the forced 20-vs-30 errors per class."""
    truth = digit_labels(labels)
    print(
        f"\n{title}\nDigit confusion (rows = true 2 / 3 / other):\n",
        confusion_matrix(truth, probabilities.argmax(axis=1), labels=np.arange(3)),
    )
    speed = labels < OTHER
    forced = probabilities[speed, :2].argmax(axis=1)
    wrong = [
        int(((forced != labels[speed]) & (labels[speed] == c)).sum()) for c in (0, 1)
    ]
    print(
        f"Forced 2-vs-3 on true 20/30 signs: errors {wrong} of "
        f"{np.bincount(labels[speed], minlength=2).tolist()}",
        flush=True,
    )
    return wrong


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Training Set")
    parser.add_argument("--k-fold", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument(
        "--sources",
        default="gtsrb",
        help="Comma-separated outside sources (" + ",".join(SOURCES) + ") or none",
    )
    parser.add_argument(
        "--no-in-sample",
        action="store_true",
        help="Fit on outside data only (Training Set tracks are used for "
        "calibration alone): the zero-shot transfer test",
    )
    parser.add_argument("--kind", default="svc", choices=("svc", "mlp"))
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="After calibrating, refit on the fitting and calibration tracks",
    )
    parser.add_argument(
        "--shrunk-copies",
        action="store_true",
        help="Also fit on copies shrunk to distant-sign size",
    )
    parser.add_argument("--save-oof", type=Path, default=None)
    parser.add_argument(
        "--save-scores",
        type=Path,
        default=None,
        help="Save raw digit-SVM scores per fold for tools/calib_report.py: "
        "from the fit-track model (for calibration rows) and from the "
        "refitted model (for validation rows), plus block N",
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    names = [] if args.sources == "none" else args.sources.split(",")
    if args.no_in_sample and not names:
        parser.error("--no-in-sample needs at least one outside source")
    with threadpool_limits(limits=1):
        images, labels, paths, groups, hashes = load_dataset(args.data_dir)
        D, augmented = load_digit_blocks(
            images, labels, groups, hashes, args.cache_dir, shrunk=args.shrunk_copies
        )
        N = (
            load_ncc_block(images, hashes, args.cache_dir)[0]
            if args.save_scores
            else None
        )
        images = None
        dumps, fold_of = {}, np.zeros(len(labels), dtype=np.int64)
        external = load_external(names, args.cache_dir)
        probabilities = np.zeros((len(labels), 3))
        for fold, train, valid in track_folds(labels, groups, args.k_fold, args.seed):
            started = time.time()
            # The same fit/calibration split as train.fit_members (seed 17).
            fit, calibration = group_holdout(
                labels[train], groups[train], fraction=0.2, seed=17
            )
            fit, calibration = train[fit], train[calibration]
            check_track_disjoint(
                select(augmented, set(groups[fit])),
                np.concatenate([groups[calibration], groups[valid]]),
                f"fold {fold} calibration+validation",
            )
            X, y = training_rows(
                D, labels, groups, fit, augmented, external, not args.no_in_sample
            )
            refit_rows = (
                training_rows(
                    D, labels, groups, train, augmented, external, not args.no_in_sample
                )
                if args.refit
                else (None, None)
            )
            model = DigitModel(args.kind, args.components).fit(
                X, y, D[calibration], digit_labels(labels[calibration]), *refit_rows
            )
            probabilities[valid] = model.predict_proba(D[valid])
            fold_of[valid] = fold
            if args.save_scores is not None:
                if not args.refit:
                    parser.error("--save-scores mirrors train.py and needs --refit")
                # Rows other than this fold's calibration (pre) or validation (post) rows are
                # never read by tools/calib_report.py; they are stored only to keep the layout
                # simple (full arrays indexed by row).
                dumps[f"DIGIT/{fold}/pre_all"] = model.pre_refit_scores(D)
                dumps[f"DIGIT/{fold}/post_all"] = model.raw_scores(D)
                dumps[f"DIGIT/{fold}/cal_rows"] = calibration
            print(
                f"Fold {fold}: fitted on {np.bincount(y, minlength=3).tolist()} rows of "
                f"[2, 3, other] in {time.time() - started:.0f}s",
                flush=True,
            )
        report(
            probabilities,
            labels,
            f"Digit model pooled OOF (seed {args.seed}, sources {args.sources}, "
            f"in-sample {not args.no_in_sample}, {args.kind})",
        )
        if args.save_oof is not None:
            args.save_oof.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.save_oof,
                probabilities=probabilities,
                labels=labels,
                groups=groups,
                names=np.asarray([p.name for p in paths]),
            )
            print(f"Saved digit OOF probabilities to {args.save_oof}")
        if args.save_scores is not None:
            args.save_scores.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.save_scores,
                labels=labels,
                groups=groups,
                fold=fold_of,
                seed=args.seed,
                N=N,
                sources=np.asarray(names),
                **dumps,
            )
            print(f"Saved digit SVM scores and block N to {args.save_scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
