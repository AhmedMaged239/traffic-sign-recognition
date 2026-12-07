"""Refit ONE ensemble member with a different block list and save its OOF probabilities.

    .venv/bin/python tools/member_experiment.py --target SP --blocks A,B,L,D --seed 42 \
        --save-oof .cache/oof/SP_ABLD-42.npz

Members are fitted independently, so swapping the saved probabilities of one member into a
baseline OOF file scores the changed ensemble
without refitting the other four. Uses the same folds, calibration split and augmented copies
as train.py, and needs the feature caches that `train.py --cache-dir .cache` and
`python -m digit_model.train` have already written.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import inference
from augment import Augmented, merge, select
from train import (
    cached_arrays,
    check_track_disjoint,
    digest,
    drop_calibration_scores,
    fit_members,
    fold_scores,
    load_dataset,
    slice_blocks,
    source_bytes,
    track_folds,
)


def missing():
    """`build` callback for cached_arrays: this tool only reads existing caches."""
    raise SystemExit(
        "Feature cache missing: run train.py --cache-dir .cache (and "
        "python -m digit_model.train for block D) first"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="SP", choices=list(inference.SPECS))
    parser.add_argument("--blocks", required=True, help="Comma-separated block names")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-fold", type=int, default=5)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--save-oof", type=Path, required=True)
    parser.add_argument(
        "--save-scores",
        type=Path,
        default=None,
        help="Also save raw SVM scores per fold (same format as train.py)",
    )
    parser.add_argument(
        "--refit", action="store_true", help="Same as train.py --calibration refit"
    )
    parser.add_argument(
        "--components", type=int, default=None, help="PCA components (default 256)"
    )
    parser.add_argument("--C", type=float, default=None, help="SVM C (default 10)")
    parser.add_argument(
        "--extra-aug-seed",
        type=int,
        default=None,
        help="Add a second set of augmented copies (cache must exist)",
    )
    args = parser.parse_args(argv)
    names = tuple(args.blocks.split(","))
    with threadpool_limits(limits=1):
        _, labels, _, groups, hashes = load_dataset(ROOT / "Training Set")
        main_key = digest(source_bytes("features.py"), inference.NEEDED_BLOCKS, *hashes)
        digit_key = digest(source_bytes("digit_model/features.py"), *hashes)
        blocks = dict(cached_arrays(args.cache_dir, "orig", main_key, missing))
        copies = dict(
            cached_arrays(
                args.cache_dir,
                "aug",
                digest(main_key, source_bytes("augment.py"), 0),
                missing,
            )
        )
        if "D" in names:
            blocks.update(cached_arrays(args.cache_dir, "orig_D", digit_key, missing))
            digit_copies = dict(
                cached_arrays(
                    args.cache_dir,
                    "aug_D",
                    digest(digit_key, source_bytes("augment.py"), 0),
                    missing,
                )
            )
            if not np.array_equal(digit_copies["_groups"], copies["_groups"]):
                raise SystemExit(
                    "Main and digit augmented copies are not the same copies"
                )
            copies["D"] = digit_copies["D"]
        copy_labels, copy_groups = (
            np.asarray(copies.pop(k)) for k in ("_labels", "_groups")
        )
        augmented = Augmented(
            copies, np.arange(len(copy_labels)), copy_labels, copy_groups
        )
        if args.extra_aug_seed is not None:
            more = dict(
                cached_arrays(
                    args.cache_dir,
                    "aug",
                    digest(main_key, source_bytes("augment.py"), args.extra_aug_seed),
                    missing,
                )
            )
            more_labels, more_groups = (
                np.asarray(more.pop(k)) for k in ("_labels", "_groups")
            )
            needed = {name: copies[name] for name in names}
            augmented = merge(
                Augmented(needed, augmented.rows, copy_labels, copy_groups),
                Augmented(
                    {name: more[name] for name in names},
                    np.arange(len(more_labels)),
                    more_labels,
                    more_groups,
                ),
            )
        inference.SPECS[args.target] = names  # this process only
        if args.components is not None:
            inference.Member.COMPONENTS = args.components
        if args.C is not None:
            inference.Member.C = args.C
        probabilities = np.zeros((len(labels), 5))
        scores, fold_of = {}, np.zeros(len(labels), dtype=np.int64)
        for fold, train, valid in track_folds(labels, groups, args.k_fold, args.seed):
            fold_augmented = select(augmented, set(groups[train]))
            check_track_disjoint(
                fold_augmented, groups[valid], f"fold {fold} validation"
            )
            members, _, _ = fit_members(
                slice_blocks(blocks, train),
                labels[train],
                groups[train],
                fold_augmented,
                True,
                [args.target],
                args.refit,
            )
            fold_of[valid] = fold
            scores.update(
                fold_scores(members, train, slice_blocks(blocks, valid), fold)
            )
            drop_calibration_scores(members)
            probabilities[valid] = members[args.target].predict_proba_blocks(
                slice_blocks(blocks, valid)
            )
        args.save_oof.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_oof,
            probabilities=probabilities,
            labels=labels,
            target=args.target,
            blocks=np.asarray(names),
            seed=args.seed,
        )
        print(f"Saved {args.target} with blocks {names} to {args.save_oof}")
        if args.save_scores is not None:
            args.save_scores.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.save_scores,
                labels=labels,
                groups=groups,
                fold=fold_of,
                seed=args.seed,
                members=np.asarray([args.target]),
                **scores,
            )
            print(f"Saved {args.target} SVM scores to {args.save_scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
