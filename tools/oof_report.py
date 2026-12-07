"""Score ensembling variants from saved out-of-fold probabilities, without refitting.

    .venv/bin/python tools/oof_report.py .cache/oof/base-42.npz [--digit .cache/oof/digit-B-42.npz]

Input is the file written by `train.py --k-fold 5 --save-oof`. Nothing here trains a model,
so every number is a pure re-combination of track-disjoint out-of-fold probabilities.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import specialist_blend

GEOMETRIC = ("zoom_in", "zoom_out", "rot_pos", "rot_neg")


def ensemble(member_probabilities, specialist_weight=0.3, weights=None):
    """The T1 graph on per-member probabilities shaped (5 members, rows, 5 classes)."""
    base = np.average(member_probabilities[:4], axis=0, weights=weights)
    return specialist_blend(base, member_probabilities[4], specialist_weight)


def digit_blend(probabilities, digit, weight, classes=2):
    """Re-split the 20/30 (classes=2) or 20/30/no-passing (classes=3) mass with the digit model."""
    share = digit[:, :classes] / np.maximum(
        digit[:, :classes].sum(axis=1, keepdims=True), 1e-15
    )
    return specialist_blend(probabilities, share, weight, classes)


def summary(probabilities, labels):
    """Weighted F1, class-0 F1, error count and the two main confusions (both ways)."""
    predictions = probabilities.argmax(axis=1)
    wrong = predictions != labels

    def pair(a, b):
        """Errors between classes a and b, in either direction."""
        return int(
            (
                wrong
                & (
                    ((labels == a) & (predictions == b))
                    | ((labels == b) & (predictions == a))
                )
            ).sum()
        )

    return {
        "wF1": f1_score(labels, predictions, average="weighted"),
        "F1_0": f1_score(labels, predictions, labels=[0], average="macro"),
        "errors": int(wrong.sum()),
        "20<->30": pair(0, 1),
        "30<->NP": pair(1, 2),
    }


def show(title, probabilities, labels, extra=""):
    """Print one summary line and return the summary."""
    s = summary(probabilities, labels)
    print(
        f"{title:<46} wF1 {s['wF1']:.4f}  class-0 F1 {s['F1_0']:.4f}  errors {s['errors']:>3}  "
        f"20<->30 {s['20<->30']:>2}  30<->NP {s['30<->NP']:>2}  {extra}"
    )
    return s


def tta(per_view, view_names, use, threshold=None):
    """Average the ensemble output over the identity view and `use`; with a threshold, only for
    rows whose identity-view confidence is below it. Returns (probabilities, share re-scored)."""
    identity = per_view[view_names.index("id")]
    averaged = np.mean(
        [identity] + [per_view[view_names.index(v)] for v in use], axis=0
    )
    if threshold is None:
        return averaged, 1.0
    unsure = identity.max(axis=1) < threshold
    out = identity.copy()
    out[unsure] = averaged[unsure]
    return out, float(unsure.mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oof", type=Path)
    parser.add_argument("--digit", type=Path, action="append", default=[])
    parser.add_argument(
        "--swap",
        type=Path,
        action="append",
        default=[],
        help="tools/member_experiment.py output: replace that member's "
        "probabilities (identity view) before scoring",
    )
    parser.add_argument("--brief", action="store_true", help="Only the baseline line")
    args = parser.parse_args(argv)
    data = np.load(args.oof)
    labels, P = data["labels"], data["probabilities"].astype(np.float64)
    member_names = [str(m) for m in data["members"]]
    for path in args.swap:
        swapped = np.load(path)
        assert np.array_equal(swapped["labels"], labels) and int(
            swapped["seed"]
        ) == int(data["seed"])
        P[:, member_names.index(str(swapped["target"]))] = swapped["probabilities"]
        print(
            f"swapped in {path.name} for member {swapped['target']} (all views get the identity view)"
        )
    views = [str(v) for v in data["views"]]
    assert [str(m) for m in data["members"]] == ["M0", "M1", "M4", "M2", "SP"]
    per_view = np.stack([ensemble(P[v]) for v in range(len(views))])
    print(f"== {args.oof.name} (seed {int(data['seed'])}) ==")
    base = per_view[0]
    show("baseline", base, labels)
    if args.brief:
        return 0
    for m, name in enumerate(data["members"]):
        show(f"  member {name} alone", P[0, m], labels)
    print("-- specialist weight")
    for weight in (0.0, 0.15, 0.3, 0.5, 0.7):
        show(f"  specialist weight {weight}", ensemble(P[0], weight), labels)
    if len(views) > 1:
        print("-- test-time views")
        for view in views[1:]:
            show(f"  single view {view} alone", per_view[views.index(view)], labels)
        sets = {
            "geometric": GEOMETRIC,
            "geometric+median": GEOMETRIC + ("median",),
            "geometric+clahe": GEOMETRIC + ("clahe",),
            "zoom only": GEOMETRIC[:2],
            "all": tuple(views[1:]),
        }
        for name, use in sets.items():
            show(f"  TTA {name}, every image", tta(per_view, views, use)[0], labels)
            for threshold in (0.9, 0.97, 0.99):
                probabilities, share = tta(per_view, views, use, threshold)
                show(
                    f"  TTA {name}, confidence < {threshold}",
                    probabilities,
                    labels,
                    f"re-scored {share:.1%}",
                )
    for path in args.digit:
        digit = np.load(path)
        assert np.array_equal(digit["labels"], labels)
        print(f"-- digit model {path.name}")
        for classes in (2, 3):
            for weight in (0.2, 0.3, 0.5):
                show(
                    f"  digit weight {weight}, re-split first {classes}",
                    digit_blend(base, digit["probabilities"], weight, classes),
                    labels,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
