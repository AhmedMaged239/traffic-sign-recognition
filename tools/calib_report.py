"""Re-fit member calibrators offline from saved SVM scores and score ensemble variants.

    .venv/bin/python tools/calib_report.py .cache/scores/refit2x-42.npz [more score files]
        [--digit .cache/scores/digit-42.npz]

Inputs are written by `train.py --k-fold 5 --save-scores` or
`tools/member_experiment.py --save-scores` (several files are merged member by member; a later
file replaces an earlier file's member). For every fold the files hold the members' pre-refit
SVM scores on that fold's calibration tracks and the final SVM scores on its validation tracks.

Leak rules: a calibrator (or blend weight) is fitted on calibration rows only, where every
input comes from a model fitted on fit tracks only; validation rows are only ever predicted.
The plain replay ("standard") must reproduce train.py's pooled OOF result exactly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import SPECS, specialist_blend
from tools.oof_report import digit_blend, show

BASE = list(SPECS)[:4]


def load_scores(paths):
    """Merge score files into {member: {fold: (cal_rows, cal_scores, valid_scores)}}."""
    merged, labels, fold_of, seed = {}, None, None, None
    for path in paths:
        data = np.load(path)
        if labels is None:
            labels, fold_of, seed = data["labels"], data["fold"], int(data["seed"])
        elif not (
            np.array_equal(labels, data["labels"])
            and np.array_equal(fold_of, data["fold"])
        ):
            raise ValueError(f"{path} was made with different rows or folds")
        for member in data["members"]:
            member = str(member)
            merged[member] = {
                fold: tuple(
                    data[f"{member}/{fold}/{part}"]
                    for part in ("cal_rows", "cal_scores", "valid_scores")
                )
                for fold in np.unique(fold_of)
            }
    return merged, labels, fold_of, seed


def calibrator(balanced=True):
    """A fresh member calibrator, configured as in inference.Member.fit_blocks."""
    return LogisticRegression(
        C=1.0, max_iter=2000, class_weight="balanced" if balanced else None
    )


def member_probabilities(scores, labels, fold_of, extra=None, use_extra=False):
    """Pooled OOF probabilities (rows, 5) of one member. With `use_extra`, the calibrator also
    gets `extra[fold] = (cal_features, valid_features)`, aligned to the calibration rows and
    to the fold's validation rows."""
    out = np.zeros((len(labels), 5))
    for fold, (cal_rows, cal_scores, valid_scores) in scores.items():
        valid = np.flatnonzero(fold_of == fold)
        if use_extra:
            cal_extra, valid_extra = extra[fold]
            # Standardise the extra inputs on the calibration rows only: unscaled, the small
            # NCC values are squeezed out by the calibrator's regularisation.
            scaler = StandardScaler().fit(cal_extra)
            cal_extra, valid_extra = (
                scaler.transform(cal_extra),
                scaler.transform(valid_extra),
            )
            cal_scores = np.hstack([cal_scores, cal_extra])
            valid_scores = np.hstack([valid_scores, valid_extra])
        model = calibrator().fit(cal_scores, labels[cal_rows])
        out[np.ix_(valid, model.classes_.astype(int))] = model.predict_proba(
            valid_scores
        )
    return out


def digit_inputs(digit, fold_of, scores, member, kind):
    """Extra calibrator inputs for `member` per fold: the digit SVM's scores (pre-refit for the
    calibration rows, refitted for the validation rows) and/or block N (no fitting)."""
    extra = {}
    for fold, (cal_rows, _, _) in scores[member].items():
        valid = np.flatnonzero(fold_of == fold)
        parts_cal, parts_valid = [], []
        if kind in ("svm", "both"):
            parts_cal.append(digit[f"DIGIT/{fold}/pre_all"][cal_rows])
            parts_valid.append(digit[f"DIGIT/{fold}/post_all"][valid])
        if kind in ("ncc", "both"):
            parts_cal.append(digit["N"][cal_rows])
            parts_valid.append(digit["N"][valid])
        extra[fold] = (np.hstack(parts_cal), np.hstack(parts_valid))
    return extra


def digit_probabilities(digit, labels, fold_of):
    """The digit model's own P(2), P(3) for the validation rows, as a 2-vs-3 split: a binary
    calibrator on [digit SVM scores, N], fitted on the fold's 20/30 calibration rows (the same
    tracks as the main members' calibration split). Column 2 (other) is zero."""
    out = np.zeros((len(labels), 3))
    for fold in np.unique(fold_of):
        cal_rows = digit[f"DIGIT/{fold}/cal_rows"]
        cal_rows = cal_rows[labels[cal_rows] < 2]
        valid = np.flatnonzero(fold_of == fold)
        cal = np.hstack(
            [digit[f"DIGIT/{fold}/pre_all"][cal_rows], digit["N"][cal_rows]]
        )
        val = np.hstack([digit[f"DIGIT/{fold}/post_all"][valid], digit["N"][valid]])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
        )
        out[valid, :2] = model.fit(cal, labels[cal_rows]).predict_proba(val)
    return out


def calibration_ensemble(scores, labels, fold, rows):
    """Ensemble probabilities on calibration `rows` (all true 20/30, so SP has scores for them),
    from the members' pre-refit scores and their calibrators. The calibrators were fitted on
    these same rows, which is mildly optimistic; that makes the arbiter trust the ensemble a
    little more than it should, i.e. it errs towards the standard model."""
    per_member = {}
    for member, folds in scores.items():
        cal_rows, cal_scores, _ = folds[fold]
        model = calibrator().fit(cal_scores, labels[cal_rows])
        position = {row: i for i, row in enumerate(cal_rows)}
        out = np.zeros((len(rows), 5))
        out[:, model.classes_.astype(int)] = model.predict_proba(
            cal_scores[[position[r] for r in rows]]
        )
        per_member[member] = out
    return ensemble(per_member)


def log_odds(probabilities):
    """log P(20) / P(30), as one column (same as digit_model.evidence.log_odds)."""
    p0, p1 = (
        np.clip(probabilities[:, 0], 1e-6, None),
        np.clip(probabilities[:, 1], 1e-6, None),
    )
    return np.log(p0 / p1)[:, None]


def arbiter(standard, scores, digit, labels, fold_of, kind="both", balanced=False):
    """(A) Re-split the 20+30 mass of rows the ensemble calls 20 or 30 with a logistic arbiter
    on [ensemble 20-vs-30 log-odds, digit inputs], fitted per fold on calibration rows that are
    truly 20 or 30. Every arbiter input on those rows comes from models fitted on fit tracks."""
    out = standard.copy()
    for fold in np.unique(fold_of):
        cal = digit[f"DIGIT/{fold}/cal_rows"]
        cal = cal[labels[cal] < 2]
        valid = np.flatnonzero(fold_of == fold)
        parts_cal = [log_odds(calibration_ensemble(scores, labels, fold, cal))]
        parts_valid = [log_odds(standard[valid])]
        if kind in ("svm", "both"):
            parts_cal.append(digit[f"DIGIT/{fold}/pre_all"][cal])
            parts_valid.append(digit[f"DIGIT/{fold}/post_all"][valid])
        if kind in ("ncc", "both"):
            parts_cal.append(digit["N"][cal])
            parts_valid.append(digit["N"][valid])
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1, max_iter=2000, class_weight="balanced" if balanced else None
            ),
        )
        model.fit(np.hstack(parts_cal), labels[cal])
        share = model.predict_proba(np.hstack(parts_valid))[:, 0]
        chosen = standard[valid].argmax(axis=1) < 2
        rows = valid[chosen]
        mass = out[rows, :2].sum(axis=1)
        out[rows, 0], out[rows, 1] = mass * share[chosen], mass * (1 - share[chosen])
    return out


def ensemble(per_member, specialist_weight=0.3):
    """The T1 graph on {member id: probabilities}: mean of the base, then SP."""
    base = np.mean([per_member[m] for m in BASE], axis=0)
    return specialist_blend(base, per_member["SP"], specialist_weight)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="+")
    parser.add_argument(
        "--digit",
        type=Path,
        default=None,
        help="digit_model.train --save-scores file of the same seed",
    )
    parser.add_argument(
        "--base-oof",
        type=Path,
        default=None,
        help="train.py --save-oof file: members missing from the score files "
        "use their saved probabilities (they cannot get digit inputs)",
    )
    parser.add_argument(
        "--oof",
        type=Path,
        default=None,
        help="train.py --save-oof file of the same run: check the replay is exact",
    )
    args = parser.parse_args(argv)
    scores, labels, fold_of, seed = load_scores(args.scores)
    print(f"== {', '.join(p.name for p in args.scores)} (seed {seed}) ==")
    per_member = {m: member_probabilities(scores[m], labels, fold_of) for m in scores}
    if args.base_oof is not None:
        saved = np.load(args.base_oof)
        if not (
            np.array_equal(saved["labels"], labels)
            and np.array_equal(saved["fold"], fold_of)
        ):
            raise ValueError("--base-oof was made with different rows or folds")
        names = [str(m) for m in saved["members"]]
        for m in set(SPECS) - set(scores):
            per_member[m] = saved["probabilities"][0, names.index(m)].astype(np.float64)
        print(f"members from {args.base_oof.name}: {sorted(set(SPECS) - set(scores))}")
    if set(SPECS) - set(per_member):
        raise ValueError(f"Missing members: {sorted(set(SPECS) - set(per_member))}")
    standard = ensemble(per_member)
    show("standard (replay of train.py)", standard, labels)
    if args.oof is not None:
        saved = np.load(args.oof)
        members = [str(m) for m in saved["members"]]
        for m, name in enumerate(members):
            gap = np.abs(saved["probabilities"][0, m] - per_member[name]).max()
            print(f"  replay vs saved OOF, member {name}: max |diff| {gap:.2e}")
    if args.digit is not None:
        digit = np.load(args.digit)
        if not (
            np.array_equal(digit["labels"], labels)
            and np.array_equal(digit["fold"], fold_of)
        ):
            raise ValueError("Digit scores were made with different rows or folds")
        print(f"-- digit model {args.digit.name} (sources {list(digit['sources'])})")
        for members, label in ((["SP"], "SP"), (list(SPECS), "all members")):
            if not set(members) <= set(scores):
                continue
            for kind in ("ncc", "svm", "both"):
                variant = dict(per_member)
                for m in members:
                    variant[m] = member_probabilities(
                        scores[m],
                        labels,
                        fold_of,
                        digit_inputs(digit, fold_of, scores, m, kind),
                        use_extra=True,
                    )
                show(
                    f"  (F) {label} calibrators + digit {kind}",
                    ensemble(variant),
                    labels,
                )
        if set(SPECS) <= set(scores):
            for kind in ("ncc", "svm", "both"):
                for balanced in (False, True):
                    show(
                        f"  (A) arbiter, digit {kind}, balanced {balanced}",
                        arbiter(
                            standard, scores, digit, labels, fold_of, kind, balanced
                        ),
                        labels,
                    )
        own = digit_probabilities(digit, labels, fold_of)
        for weight in (0.2, 0.3, 0.5):
            show(
                f"  (P) re-split 20/30 with digit, weight {weight}",
                digit_blend(standard, own, weight, 2),
                labels,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
