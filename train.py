"""Train T1 with track-disjoint validation and calibration."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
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

import tta
from augment import Augmented, build_augmented, merge, select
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


def digest(*parts):
    """Short stable key for cache folders."""
    state = hashlib.sha256()
    for part in parts:
        state.update(part if isinstance(part, bytes) else str(part).encode())
        state.update(b"\0")
    return state.hexdigest()[:12]


def source_bytes(*names):
    return b"".join((ROOT / name).read_bytes() for name in names)


def cached_arrays(cache_dir, name, key, build):
    """Return `build()` (a dict of arrays), stored as one .npy per entry under
    `cache_dir/name-key/` and reloaded memory-mapped. With no cache_dir, just build."""
    if cache_dir is None:
        return build()
    folder = Path(cache_dir) / f"{name}-{key}"
    if not (folder / "complete.npy").exists():
        arrays = build()
        scratch = folder.with_name(f"{folder.name}.tmp{os.getpid()}")
        scratch.mkdir(parents=True, exist_ok=True)
        for entry, values in arrays.items():
            np.save(scratch / f"{entry}.npy", values)
        np.save(scratch / "complete.npy", np.asarray(sorted(arrays)))
        try:
            scratch.rename(folder)
        except OSError:  # another process finished the same cache first
            for file in scratch.iterdir():
                file.unlink()
            scratch.rmdir()
        print(f"Cached {name} in {folder}", flush=True)
    return {str(entry): np.load(folder / f"{entry}.npy", mmap_mode="r")
            for entry in np.load(folder / "complete.npy")}


def check_track_disjoint(augmented, held_out_groups, what):
    """Fail if any augmented copy comes from a held-out track (the per-track leak rule)."""
    if augmented is None:
        return
    overlap = set(augmented.groups) & set(held_out_groups)
    print(f"Augmented copies: {len(augmented.rows)} from {len(set(augmented.groups))} tracks; "
          f"overlap with {what} tracks: {len(overlap)}", flush=True)
    if overlap:
        raise AssertionError(f"Augmented copies leak into {what} tracks: {sorted(overlap)[:5]}")


def fit_members(blocks, labels, groups, augmented=None, balanced_calibration=True,
                member_ids=None, refit=False):
    """Fit the requested members (default: all of SPECS) on one fit/calibration track split.
    `augmented` is an `augment.Augmented` view; only copies whose source track is a fitting
    track are used before calibration, so calibration tracks never see augmented data. With
    `refit`, each SVM is fitted again on all of `groups` (and all of `augmented`) afterwards."""
    fit, calibration = group_holdout(labels, groups, fraction=0.2, seed=17)
    extra = select(augmented, set(groups[fit]))
    check_track_disjoint(extra, groups[calibration], "calibration")
    members = {}
    for model_id in member_ids or SPECS:
        started = time.time()
        members[model_id] = Member(model_id, balanced_calibration).fit_blocks(
            blocks, labels, fit, calibration, extra, augmented, refit)
        print(f"Fitted {model_id} in {time.time() - started:.1f}s", flush=True)
    return members, fit, calibration


def assemble(members):
    """The T1 graph: soft vote of the four base members, then the 0-2 specialist."""
    return Specialist(SoftVote([members[m] for m in list(SPECS)[:4]]), members["SP"], weight=0.3)


def fit_t1_ensemble(blocks, labels, groups, augmented=None, balanced_calibration=True,
                    refit=False):
    members, fit, calibration = fit_members(blocks, labels, groups, augmented,
                                            balanced_calibration, refit=refit)
    model = assemble(members)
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


def track_folds(labels, groups, k, seed):
    """Yield (fold number, train rows, validation rows); whole tracks stay on one side."""
    unique, first = np.unique(groups, return_index=True)
    group_labels = labels[first]
    if k < 2 or k > np.bincount(group_labels).min():
        raise ValueError(
            "k must be between 2 and the minimum class track count")
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    for fold, (train_groups, valid_groups) in enumerate(splitter.split(unique, group_labels), 1):
        yield (fold, np.flatnonzero(np.isin(groups, unique[train_groups])),
               np.flatnonzero(np.isin(groups, unique[valid_groups])))


def run_k_fold_cv(blocks, labels, groups, k, seed=42, augmented=None,
                  balanced_calibration=True, member_ids=None, views=None, save_oof=None,
                  names=None, refit=False):
    """Track-grouped k-fold. `views` maps a test-time view name to the feature blocks of every
    image under that view; `save_oof` stores each member's out-of-fold probabilities for every
    view, so ensembling variants can be scored later without refitting."""
    member_ids = list(member_ids or SPECS)
    complete = member_ids == list(SPECS)
    views = {"id": blocks, **(views or {})}
    predictions = np.empty(len(labels), dtype=np.int64)
    probabilities = np.zeros((len(views), len(member_ids), len(labels), 5), np.float32)
    fold_of = np.zeros(len(labels), dtype=np.int64)
    for fold, train, valid in track_folds(labels, groups, k, seed):
        fold_of[valid] = fold
        fold_augmented = select(augmented, set(groups[train]))
        check_track_disjoint(fold_augmented, groups[valid], f"fold {fold} validation")
        members, _, _ = fit_members(slice_blocks(blocks, train), labels[train], groups[train],
                                    fold_augmented, balanced_calibration, member_ids, refit)
        for v, view_blocks in enumerate(views.values()):
            held_out = slice_blocks(view_blocks, valid)
            for m, model_id in enumerate(member_ids):
                probabilities[v, m, valid] = members[model_id].predict_proba_blocks(held_out)
        if complete:
            predictions[valid] = assemble(members).predict_blocks(slice_blocks(blocks, valid))
            evaluate_predictions(
                predictions[valid], labels[valid], f"Track-disjoint fold {fold}")
    if save_oof is not None:
        save_oof = Path(save_oof)
        save_oof.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_oof, probabilities=probabilities, labels=labels, groups=groups,
                            members=np.asarray(member_ids), views=np.asarray(list(views)),
                            fold=fold_of, seed=seed,
                            names=np.asarray([] if names is None else names))
        print(f"Saved member OOF probabilities to {save_oof}", flush=True)
    if not complete:
        for m, model_id in enumerate(member_ids):
            evaluate_predictions(probabilities[0, m].argmax(axis=1), labels,
                                 f"Member {model_id} alone, pooled OOF (seed {seed})")
        return None
    return evaluate_predictions(predictions, labels, f"Pooled track-disjoint OOF (seed {seed})")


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
    parser.add_argument("--output-zip", type=Path, default=None,
                        help=f"Where to save the final model (default {MODEL_PATH.name}; with "
                             "--k-fold the final fit is skipped unless this is given)")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--k-fold", nargs="?", const=5, type=int, default=0)
    parser.add_argument("--seed", type=int, default=42,
                        help="Track-fold shuffling seed for --k-fold (augmentation uses "
                             "--aug-seed)")
    parser.add_argument("--aug-seed", type=int, default=0,
                        help="Random seed for the training-time augmentation copies")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable training-time augmentation (reproduces the original T1)")
    parser.add_argument("--eval", "--train-error",
                        dest="show_train_error", action="store_true")
    parser.add_argument("--calibration", choices=("holdout", "refit"), default=None,
                        help="refit (default): after calibrating on 20%% of the tracks, refit "
                             "the SVMs on all tracks. holdout: the SVMs never see the "
                             "calibration tracks (the original T1; default with --no-augment)")
    parser.add_argument("--extra-aug-seed", type=int, default=None,
                        help="Add a second full set of augmented copies built with this seed "
                             "(doubles the corruption and jitter copies)")
    parser.add_argument("--shrunk-copies", action="store_true",
                        help="Also train on copies shrunk to distant-sign size (25-34 px)")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Reuse feature blocks between runs (e.g. .cache)")
    parser.add_argument("--save-oof", type=Path, default=None,
                        help="With --k-fold: save every member's OOF probabilities (.npz), "
                             "including the test-time views in tta.py")
    parser.add_argument("--members", default=None,
                        help="With --k-fold: comma-separated subset of members to fit "
                             "(evaluation only, no ensemble and no final fit)")
    args = parser.parse_args(argv)
    member_ids = args.members.split(",") if args.members else None
    refit = (args.calibration or ("holdout" if args.no_augment else "refit")) == "refit"
    if member_ids and (not args.k_fold or args.output_zip is not None
                       or not set(member_ids) <= set(SPECS)):
        parser.error("--members needs --k-fold, no --output-zip, and ids from "
                     + ",".join(SPECS))
    if not 0 < args.val_split < 0.5:
        parser.error("--val-split must be greater than zero and less than 0.5")
    if args.k_fold != 0 and args.k_fold < 2:
        parser.error("--k-fold must be at least 2")
    with threadpool_limits(limits=1):
        images, labels, paths, groups, hashes = load_dataset(args.data_dir)
        data_key = digest(source_bytes("features.py"), NEEDED_BLOCKS, *hashes)
        blocks = cached_arrays(args.cache_dir, "orig", data_key,
                               lambda: image_blocks(images, NEEDED_BLOCKS))
        augmented = None
        if not args.no_augment:
            started = time.time()

            def load_copies(name, shrunk, seed=args.aug_seed):
                def build_copies():
                    built = build_augmented(images, labels, groups, NEEDED_BLOCKS,
                                            seed=seed, shrunk=shrunk)
                    return {**built.blocks, "_labels": built.labels, "_groups": built.groups}

                copies = dict(cached_arrays(
                    args.cache_dir, name, digest(data_key, source_bytes("augment.py"), seed),
                    build_copies))
                copy_labels, copy_groups = (np.asarray(copies.pop(k))
                                            for k in ("_labels", "_groups"))
                return Augmented(copies, np.arange(len(copy_labels)), copy_labels, copy_groups)

            augmented = load_copies("aug", False)
            if args.shrunk_copies:
                augmented = merge(augmented, load_copies("shrunk", True))
            if args.extra_aug_seed is not None:  # a second, different set of copies
                augmented = merge(augmented, load_copies("aug", False, args.extra_aug_seed))
            print(f"Built {len(augmented.rows)} augmented copies (seed {args.aug_seed}) in "
                  f"{time.time() - started:.0f}s", flush=True)
        views = None
        if args.k_fold and args.save_oof is not None:
            views = {name: cached_arrays(
                args.cache_dir, f"view_{name}", digest(data_key, source_bytes("tta.py")),
                lambda view=view: image_blocks([view(im) for im in images], NEEDED_BLOCKS))
                for name, view in tta.VIEWS.items()}
        images = None  # free the decoded images; only feature blocks are needed now
        balanced = not args.no_augment
        if args.k_fold:
            run_k_fold_cv(blocks, labels, groups, args.k_fold, args.seed, augmented, balanced,
                          member_ids, views, args.save_oof, [p.name for p in paths], refit)
            if args.output_zip is None:
                print("K-fold only: skipping the final fit (pass --output-zip to save a model)",
                      flush=True)
                return 0
        else:
            train, valid = group_holdout(labels, groups, args.val_split)
            holdout_augmented = select(augmented, set(groups[train]))
            check_track_disjoint(holdout_augmented, groups[valid], "holdout validation")
            model = fit_t1_ensemble(slice_blocks(blocks, train), labels[train], groups[train],
                                    holdout_augmented, balanced, refit)
            fit = train[np.isin(groups[train], model.fit_groups_)]
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, fit)), labels[fit], "Fitting-track performance")
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, valid)), labels[valid], "Track-disjoint validation")
        output_zip = args.output_zip or MODEL_PATH
        model = fit_t1_ensemble(blocks, labels, groups, augmented, balanced, refit)
        model.training_hashes_ = sorted(set(hashes))
        if args.show_train_error:
            evaluate_predictions(model.predict_blocks(
                blocks), labels, "All development data (includes calibration; NOT a test)")
        package_model(model, output_zip)
        restored = load_model(output_zip)
        sample = slice_blocks(blocks, np.arange(min(64, len(labels))))
        np.testing.assert_allclose(model.predict_proba_blocks(
            sample), restored.predict_proba_blocks(sample), atol=1e-12, rtol=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
