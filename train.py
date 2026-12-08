"""Train T1 with track-disjoint validation and calibration."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import tta
from augment import Augmented, build_augmented, merge, select
from features import read_image, stack
from inference import (
    MODEL_PATH,
    NEEDED_BLOCKS,
    SPECS,
    DigitSplit,
    Member,
    SoftVote,
    Specialist,
    compact_model,
    group_holdout,
    image_blocks,
    load_model,
    specialist_blend,
)

ROOT = Path(__file__).resolve().parent
JOBS = {"n": 1}  # members fitted at once (train.py --jobs)


def augment_counts():
    """Copy counts per class, part of every augmentation cache key (they can be overridden)."""
    import augment

    return repr((augment.CORRUPT_COPIES, augment.JITTER_COPIES, augment.SHRINK_COPIES,
                 augment.JITTER["fn"].__name__, augment.JITTER["skip"]))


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
    def fit_one(model_id):
        started = time.time()
        member = Member(model_id, balanced_calibration).fit_blocks(
            blocks, labels, fit, calibration, extra, augmented, refit)
        print(f"Fitted {model_id} in {time.time() - started:.1f}s", flush=True)
        return member

    # Members are independent; libsvm releases the GIL while fitting, so threads run the fits
    # in parallel without copying the feature arrays. Results keep SPECS order.
    ids = list(member_ids or SPECS)
    with ThreadPoolExecutor(max_workers=max(1, min(JOBS["n"], len(ids)))) as pool:
        fitted = list(pool.map(fit_one, ids))
    return dict(zip(ids, fitted)), fit, calibration


def drop_calibration_scores(members):
    """Remove the transient pre-refit calibration scores (they must not be packaged)."""
    for member in members.values():
        member.__dict__.pop("_calibration", None)


def fold_scores(members, train, valid_blocks, fold):
    """Per member: global calibration rows with their pre-refit SVM scores, and the
    validation rows' scores from the final (refitted) SVM. Calibrators are not applied."""
    out = {}
    for model_id, member in members.items():
        rows, scores = member._calibration
        out[f"{model_id}/{fold}/cal_rows"] = train[rows]
        out[f"{model_id}/{fold}/cal_scores"] = scores.astype(np.float64)
        out[f"{model_id}/{fold}/valid_scores"] = member.estimator.decision_function(
            stack(valid_blocks, member.blocks)).astype(np.float64)
    return out


class DigitConfig(NamedTuple):
    """What fit_digit needs: the mode ("split" or "arbiter"), the font templates of block N, an
    `augment.Augmented` view of block-D copies and any outside digit rows (digit model only)."""
    mode: str
    templates: dict
    augmented: Augmented
    external: dict


def calibration_ensemble(members, rows):
    """The T1 ensemble's probabilities on calibration `rows` from the members' pre-refit scores
    (their calibrators were fitted on these rows: mildly optimistic, so an arbiter trusts the
    ensemble slightly more than it should). `rows` must be calibration rows of every member."""
    per_member = {}
    for model_id, member in members.items():
        cal_rows, scores = member._calibration
        position = {int(row): i for i, row in enumerate(cal_rows)}
        out = np.zeros((len(rows), 5))
        out[:, member.classes_.astype(int)] = member.calibrator.predict_proba(
            scores[[position[int(row)] for row in rows]])
        per_member[model_id] = out
    base = np.mean([per_member[m] for m in list(SPECS)[:4]], axis=0)
    return specialist_blend(base, per_member["SP"], 0.3)


def fit_digit(blocks, labels, groups, members, fit, calibration, digit):
    """Digit evidence on the members' own fit/calibration split (see digit_model/evidence.py).
    The digit SVM sees fit tracks (+ their copies + outside rows); the share model is fitted on
    the calibration tracks' 20/30 rows; then the SVM is refitted on every track in `groups`."""
    from digit_model.evidence import DigitEvidence
    from digit_model.train import training_rows

    check_track_disjoint(select(digit.augmented, set(groups[fit])), groups[calibration],
                         "digit calibration")
    evidence = DigitEvidence(digit.templates, digit.mode)
    evidence.fit_svm(*training_rows(blocks["D"], labels, groups, fit, digit.augmented,
                                    digit.external))
    cal = calibration[labels[calibration] < 2]
    evidence.fit_share(slice_blocks(blocks, cal), calibration_ensemble(members, cal),
                       labels[cal])
    evidence.fit_svm(*training_rows(blocks["D"], labels, groups, np.arange(len(labels)),
                                    digit.augmented, digit.external))
    return evidence


def assemble(members):
    """The T1 graph: soft vote of the four base members, then the 0-2 specialist."""
    return Specialist(SoftVote([members[m] for m in list(SPECS)[:4]]), members["SP"], weight=0.3)


def fit_t1_ensemble(blocks, labels, groups, augmented=None, balanced_calibration=True,
                    refit=False, digit=None):
    members, fit, calibration = fit_members(blocks, labels, groups, augmented,
                                            balanced_calibration, refit=refit)
    evidence = None if digit is None else fit_digit(blocks, labels, groups, members, fit,
                                                     calibration, digit)
    drop_calibration_scores(members)
    model = assemble(members)
    if evidence is not None:
        model = DigitSplit(model, evidence)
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


def stress_outputs(model, members, images, indices, labels, prefix):
    """Predictions of the assembled `model` (and each member's probabilities) on `images[i]`,
    i in `indices`, clean and under every shift of tools/stress.py. Evaluation only."""
    from tools.stress import SHIFTS, shifted

    needed = sorted(model.needed_blocks)
    out = {f"{prefix}/labels": labels[indices]}
    for name in ("clean", *SHIFTS):
        started = time.time()
        views = ([images[i] for i in indices] if name == "clean"
                 else shifted(images, name, indices))
        view_blocks = image_blocks(views, needed)
        out[f"{prefix}/{name}/pred"] = model.predict_blocks(view_blocks)
        out[f"{prefix}/{name}/members"] = np.stack(
            [m.predict_proba_blocks(view_blocks) for m in members.values()]).astype(np.float32)
        wrong = (out[f"{prefix}/{name}/pred"] != labels[indices]).mean()
        print(f"  {prefix} {name:<10} error {wrong:.4f} ({time.time() - started:.0f}s)",
              flush=True)
    return out


FOLD_FLOAT16 = {"on": False}


def run_k_fold_cv(blocks, labels, groups, k, seed=42, augmented=None,
                  balanced_calibration=True, member_ids=None, views=None, save_oof=None,
                  names=None, refit=False, save_scores=None, digit=None, only_fold=None,
                  fold_out=None, stress_images=None, external=None):
    """Track-grouped k-fold. `views` maps a test-time view name to the feature blocks of every
    image under that view; `save_oof` stores each member's out-of-fold probabilities for every
    view, so ensembling variants can be scored later without refitting. `save_scores` stores
    raw SVM scores (pre-refit on calibration rows, final on validation rows) so calibrators
    can be re-fitted offline (tools/calib_report.py)."""
    member_ids = list(member_ids or SPECS)
    complete = member_ids == list(SPECS)
    views = {"id": blocks, **(views or {})}
    predictions = np.empty(len(labels), dtype=np.int64)
    probabilities = np.zeros((len(views), len(member_ids), len(labels), 5), np.float32)
    fold_of = np.zeros(len(labels), dtype=np.int64)
    scores = {}
    for fold, train, valid in track_folds(labels, groups, k, seed):
        if only_fold is not None and fold != only_fold:
            continue
        fold_of[valid] = fold
        fold_augmented = select(augmented, set(groups[train]))
        check_track_disjoint(fold_augmented, groups[valid], f"fold {fold} validation")
        members, fit, calibration = fit_members(
            slice_blocks(blocks, train), labels[train], groups[train], fold_augmented,
            balanced_calibration, member_ids, refit)
        evidence = None
        if digit is not None and complete:
            fold_digit = digit._replace(augmented=select(digit.augmented, set(groups[train])))
            check_track_disjoint(fold_digit.augmented, groups[valid],
                                 f"fold {fold} digit validation")
            evidence = fit_digit(slice_blocks(blocks, train), labels[train], groups[train],
                                 members, fit, calibration, fold_digit)
        scores.update(fold_scores(members, train, slice_blocks(blocks, valid), fold))
        drop_calibration_scores(members)
        for v, view_blocks in enumerate(views.values()):
            held_out = slice_blocks(view_blocks, valid)
            for m, model_id in enumerate(member_ids):
                probabilities[v, m, valid] = members[model_id].predict_proba_blocks(held_out)
        if complete:
            model = assemble(members)
            if evidence is not None:
                model = DigitSplit(model, evidence)
            predictions[valid] = model.predict_blocks(slice_blocks(blocks, valid))
            evaluate_predictions(
                predictions[valid], labels[valid], f"Track-disjoint fold {fold}")
        if fold_out is not None:
            out = {"fold": fold, "seed": seed, "k": k, "valid": valid, "train": train,
                   "labels": labels, "groups": groups, "members": np.asarray(member_ids),
                   "member_probs": probabilities[0][:, valid]}
            out.update({f"scores/{key}": value for key, value in scores.items()
                        if f"/{fold}/" in key})
            if complete:
                out["pred"] = predictions[valid]
                out["train_pred"] = model.predict_blocks(slice_blocks(blocks, train))
                if stress_images is not None:
                    out.update(stress_outputs(model, members, stress_images, valid, labels,
                                              "stress"))
                if external is not None:
                    ext_images, ext_labels = external
                    out.update(stress_outputs(model, members, ext_images,
                                              np.arange(len(ext_labels)), ext_labels,
                                              "external"))
            fold_out = Path(fold_out)
            fold_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(fold_out, **out)
            print(f"Saved fold {fold} outputs to {fold_out}", flush=True)
            if complete and FOLD_FLOAT16["on"]:
                # Same fitted fold model, re-scored with float16 support vectors (as
                # --sv-dtype float16 would ship it), saved next to the float32 outputs.
                compact_model(model, "float16")
                out16 = {key: value for key, value in out.items()
                         if not key.startswith(("stress/", "external/"))}
                out16["member_probs"] = np.stack([members[model_id].predict_proba_blocks(
                    slice_blocks(blocks, valid)) for model_id in member_ids]).astype(np.float32)
                out16["pred"] = model.predict_blocks(slice_blocks(blocks, valid))
                out16["train_pred"] = model.predict_blocks(slice_blocks(blocks, train))
                if stress_images is not None:
                    out16.update(stress_outputs(model, members, stress_images, valid, labels,
                                                "stress"))
                if external is not None:
                    out16.update(stress_outputs(model, members, ext_images,
                                                np.arange(len(ext_labels)), ext_labels,
                                                "external"))
                path16 = fold_out.parent / "float16" / fold_out.name
                path16.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path16, **out16)
                changed = int((out16["pred"] != out["pred"]).sum())
                print(f"Saved float16 fold {fold} outputs to {path16} "
                      f"({changed} validation labels changed)", flush=True)
            return None
    if save_oof is not None:
        save_oof = Path(save_oof)
        save_oof.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_oof, probabilities=probabilities, labels=labels, groups=groups,
                            members=np.asarray(member_ids), views=np.asarray(list(views)),
                            fold=fold_of, seed=seed,
                            names=np.asarray([] if names is None else names))
        print(f"Saved member OOF probabilities to {save_oof}", flush=True)
    if save_scores is not None:
        save_scores = Path(save_scores)
        save_scores.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_scores, labels=labels, groups=groups, fold=fold_of, seed=seed,
                            members=np.asarray(member_ids), **scores)
        print(f"Saved member SVM scores to {save_scores}", flush=True)
    if not complete:
        for m, model_id in enumerate(member_ids):
            evaluate_predictions(probabilities[0, m].argmax(axis=1), labels,
                                 f"Member {model_id} alone, pooled OOF (seed {seed})")
        return None
    return evaluate_predictions(predictions, labels, f"Pooled track-disjoint OOF (seed {seed})")


def package_model(model, output_zip, sv_dtype="float32"):
    compact_model(model, sv_dtype)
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
    parser.add_argument("--extra-aug-seed", type=lambda v: None if v == "none" else int(v),
                        default=1,
                        help="Seed of a second full set of augmented copies (doubles the "
                             "corruption and jitter copies; default 1), or none")
    parser.add_argument("--shrunk-copies", action="store_true",
                        help="Also train on copies shrunk to distant-sign size (25-34 px)")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Reuse feature blocks between runs (e.g. .cache)")
    parser.add_argument("--save-oof", type=Path, default=None,
                        help="With --k-fold: save every member's OOF probabilities (.npz), "
                             "including the test-time views in tta.py")
    parser.add_argument("--digit", choices=("none", "split", "arbiter"), default=None,
                        help="Digit evidence for 20 vs 30 (digit_model/): split = blend its "
                             "P(20 | 20 or 30) in with weight 0.3; arbiter = a calibration-track "
                             "logistic arbiter over the ensemble's log-odds and the evidence "
                             "(default arbiter; none with --no-augment)")
    parser.add_argument("--digit-sources", default="none",
                        help="Outside rows for the digit SVM only (digit_model/data.py "
                             "SOURCES, comma-separated) or none")
    parser.add_argument("--save-scores", type=Path, default=None,
                        help="With --k-fold: save raw SVM scores per fold (.npz) for offline "
                             "calibrator experiments (tools/calib_report.py)")
    parser.add_argument("--members", default=None,
                        help="With --k-fold: comma-separated subset of members to fit "
                             "(evaluation only, no ensemble and no final fit)")
    parser.add_argument("--fold", type=int, default=None,
                        help="With --k-fold: run only this fold (1-based) and save its outputs "
                             "to --fold-out (tools/merge_folds.py stitches the folds)")
    parser.add_argument("--fold-out", type=Path, default=None)
    parser.add_argument("--stress", action="store_true",
                        help="With --fold: also predict the fold's validation images under "
                             "every shift of tools/stress.py")
    parser.add_argument("--external-zips", nargs=2, type=Path, default=None,
                        metavar=("IMAGES_ZIP", "LABELS_ZIP"),
                        help="With --fold --stress: also score the official GTSRB test images "
                             "(evaluation only, never trained on)")
    parser.add_argument("--member-c", type=float, default=None,
                        help="Override the SVM C of every member (audit)")
    parser.add_argument("--class0-copies", default=None, metavar="CORRUPT,JITTER",
                        help="Override class 0's corruption,jitter copy counts (audit)")
    parser.add_argument("--broad-copies", action="store_true",
                        help="Jitter copies use augment.broad (wider geometry, photometric "
                             "and capture artefacts) instead of augment.jitter")
    parser.add_argument("--skip-holdout", action="store_true",
                        help="Without --k-fold: skip the holdout-validation fit and only do "
                             "the final fit (about 14 of 40 minutes on a CI runner)")
    parser.add_argument("--broad-skip", default="", metavar="CLASSES",
                        help="With --broad-copies: comma-separated classes that keep the "
                             "original jitter copies (e.g. 0)")
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1),
                        help="Members fitted at once, in threads (default: CPU count, max 5). "
                             "Same model for any value; each concurrent fit holds its own "
                             "training matrix, so memory grows with it")
    parser.add_argument("--svm-cache-mb", type=int, default=None,
                        help="libsvm kernel cache per fit in MB (speed only; default 128)")
    parser.add_argument("--sv-dtype", choices=("float32", "float16"), default="float32",
                        help="Support-vector storage in model.zip: float32 is lossless, "
                             "float16 rounds them (smaller file; check with "
                             "tools/compare_models.py)")
    parser.add_argument("--fold-float16", action="store_true",
                        help="With --fold-out: also score the same fold model with float16 "
                             "support vectors, saved under float16/ next to --fold-out")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build the --cache-dir feature caches and exit")
    args = parser.parse_args(argv)
    if args.fold is not None and (not args.k_fold or args.fold_out is None
                                  or args.output_zip is not None):
        parser.error("--fold needs --k-fold and --fold-out, and no --output-zip")
    if (args.stress or args.external_zips) and args.fold is None:
        parser.error("--stress and --external-zips need --fold")
    JOBS["n"] = max(1, args.jobs)
    FOLD_FLOAT16["on"] = args.fold_float16
    if args.svm_cache_mb is not None:
        Member.CACHE_MB = args.svm_cache_mb
    if args.member_c is not None:
        Member.C = args.member_c
    if args.broad_copies:
        import augment

        augment.JITTER["fn"] = augment.broad
        augment.JITTER["skip"] = tuple(int(c) for c in args.broad_skip.split(",") if c)
    if args.class0_copies:
        import augment

        augment.CORRUPT_COPIES[0], augment.JITTER_COPIES[0] = (
            int(v) for v in args.class0_copies.split(","))
    member_ids = args.members.split(",") if args.members else None
    refit = (args.calibration or ("holdout" if args.no_augment else "refit")) == "refit"
    args.digit = args.digit or ("none" if args.no_augment else "arbiter")
    if args.extra_aug_seed is not None and args.extra_aug_seed == args.aug_seed:
        parser.error("--extra-aug-seed must differ from --aug-seed (or be none)")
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
                    args.cache_dir, name, digest(data_key, source_bytes("augment.py"), seed,
                                                 augment_counts()),
                    build_copies))
                copy_labels, copy_groups = (np.asarray(copies.pop(k))
                                            for k in ("_labels", "_groups"))
                return Augmented(copies, np.arange(len(copy_labels)), copy_labels, copy_groups)

            augmented = load_copies("aug", False)
            if args.shrunk_copies:
                augmented = merge(augmented, load_copies("shrunk", True))
            if args.extra_aug_seed is not None:  # a second, different set of copies
                augmented = merge(augmented, load_copies("aug", False, args.extra_aug_seed))
            seeds = [args.aug_seed] + ([] if args.extra_aug_seed is None else [args.extra_aug_seed])
            print(f"Built {len(augmented.rows)} augmented copies (seeds {seeds}) in "
                  f"{time.time() - started:.0f}s", flush=True)
        views = None
        if args.k_fold and args.save_oof is not None:
            views = {name: cached_arrays(
                args.cache_dir, f"view_{name}", digest(data_key, source_bytes("tta.py")),
                lambda view=view: image_blocks([view(im) for im in images], NEEDED_BLOCKS))
                for name, view in tta.VIEWS.items()}
        digit = None
        if args.digit != "none":
            from digit_model.train import (
                load_digit_blocks,
                load_external,
                load_ncc_block,
            )

            D, digit_augmented = load_digit_blocks(images, labels, groups, hashes,
                                                   args.cache_dir)
            N, templates = load_ncc_block(images, hashes, args.cache_dir)
            blocks = {**blocks, "D": D, "N": N}
            names = [] if args.digit_sources == "none" else args.digit_sources.split(",")
            digit = DigitConfig(args.digit, templates, digit_augmented,
                                load_external(names, args.cache_dir))
        if args.prepare_only:
            print("Feature caches are ready (--prepare-only)", flush=True)
            return 0
        stress_images = images if args.stress else None
        external = None
        if args.external_zips:
            from tools.stress import load_gtsrb_test

            external = load_gtsrb_test(*args.external_zips)
        images = None  # free the decoded images; only feature blocks are needed now
        balanced = not args.no_augment
        if args.k_fold:
            run_k_fold_cv(blocks, labels, groups, args.k_fold, args.seed, augmented, balanced,
                          member_ids, views, args.save_oof, [p.name for p in paths], refit,
                          args.save_scores, digit, args.fold, args.fold_out, stress_images,
                          external)
            if args.output_zip is None:
                print("K-fold only: skipping the final fit (pass --output-zip to save a model)",
                      flush=True)
                return 0
        elif not args.skip_holdout:
            train, valid = group_holdout(labels, groups, args.val_split)
            holdout_augmented = select(augmented, set(groups[train]))
            check_track_disjoint(holdout_augmented, groups[valid], "holdout validation")
            holdout_digit = None if digit is None else digit._replace(
                augmented=select(digit.augmented, set(groups[train])))
            model = fit_t1_ensemble(slice_blocks(blocks, train), labels[train], groups[train],
                                    holdout_augmented, balanced, refit, holdout_digit)
            fit = train[np.isin(groups[train], model.fit_groups_)]
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, fit)), labels[fit], "Fitting-track performance")
            evaluate_predictions(model.predict_blocks(slice_blocks(
                blocks, valid)), labels[valid], "Track-disjoint validation")
        output_zip = args.output_zip or MODEL_PATH
        model = fit_t1_ensemble(blocks, labels, groups, augmented, balanced, refit, digit)
        model.training_hashes_ = sorted(set(hashes))
        if args.show_train_error:
            evaluate_predictions(model.predict_blocks(
                blocks), labels, "All development data (includes calibration; NOT a test)")
        package_model(model, output_zip, args.sv_dtype)
        restored = load_model(output_zip)
        sample = slice_blocks(blocks, np.arange(min(64, len(labels))))
        np.testing.assert_allclose(model.predict_proba_blocks(
            sample), restored.predict_proba_blocks(sample), atol=1e-12, rtol=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
