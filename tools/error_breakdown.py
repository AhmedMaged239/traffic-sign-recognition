"""Where do the out-of-fold errors come from? Analysis only; trains nothing.

    .venv/bin/python tools/error_breakdown.py .cache/oof/base-42.npz

Breaks the baseline ensemble's errors down by track, by source image size and by corruption
kind. The corruption kind comes from comparing each Training Set image with its GTSRB original
in external/ (allowed for analysis; the main model never trains on those originals).
"""

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.oof_report import ensemble

GTSRB_CLASS = {0: 0, 1: 1, 2: 10, 3: 11, 4: 35}
ORIGINALS = ROOT / "external" / "GTSRB" / "Final_Training" / "Images"
DIGIT_BOX = (14, 14, 26, 34)  # tens digit on the 48x48 canvas


def describe(label, name):
    """(min side, corruption kind, share of the digit box that was changed)."""
    image = cv2.imread(str(ROOT / "Training Set" / str(label) / name)).astype(np.int16)
    _, track, frame = Path(name).stem.split("_")
    original = cv2.imread(
        str(ORIGINALS / f"{GTSRB_CLASS[label]:05d}" / f"{track}_{frame}.ppm")
    )
    side = min(image.shape[:2])
    if original is None or original.shape != image.shape:
        return side, "unknown", 0.0
    changed = (image != original.astype(np.int16)).any(axis=2)
    if not changed.any():
        return side, "clean", 0.0
    h, w = changed.shape
    x0, y0, x1, y1 = (round(v * s / 48) for v, s in zip(DIGIT_BOX, (w, h, w, h)))
    in_digit = float(changed[y0:y1, x0:x1].mean())
    if changed.mean() < 0.9:
        pixels = image[changed]
        if (pixels.max(axis=1) < 60).mean() > 0.7:
            return side, "local dark (occluder)", in_digit
        if (pixels.min(axis=1) > 180).mean() > 0.7:
            return side, "local bright (specks/glare)", in_digit
        return side, "local mixed", in_digit
    delta = float((image - original)[changed].mean())
    blocky = float((image[:, 1:] == image[:, :-1]).all(axis=2).mean())
    kind = (
        "global pixelated"
        if blocky > 0.4
        else "global brighter (haze)"
        if delta > 15
        else "global darker"
        if delta < -15
        else "global other (warp/blur)"
    )
    return side, kind, in_digit


def main(argv):
    """Print the error tables for the OOF file argv[1] (from train.py --save-oof)."""
    data = np.load(argv[1])
    labels, names, groups = data["labels"], data["names"], data["groups"]
    predictions = ensemble(data["probabilities"][0].astype(np.float64)).argmax(axis=1)
    wrong = np.flatnonzero(predictions != labels)
    print(f"{len(wrong)} errors of {len(labels)}")
    info = [describe(int(labels[i]), str(names[i])) for i in range(len(labels))]
    sides = np.array([s for s, _, _ in info])
    kinds = np.array([k for _, k, _ in info])
    covered = np.array([c for _, _, c in info])

    print("\nBy corruption kind (errors / images, error rate):")
    for kind, count in Counter(kinds).most_common():
        errors = int((kinds[wrong] == kind).sum())
        print(f"  {kind:<28} {errors:>3} / {count:>4}  {errors / count:.2%}")
    print("\nBy source image size (min side):")
    for low, high in ((0, 30), (30, 36), (36, 48), (48, 70), (70, 999)):
        mask = (sides >= low) & (sides < high)
        errors = int(mask[wrong].sum())
        print(
            f"  {low:>3}-{high:<3} px  {errors:>3} / {int(mask.sum()):>4}  {errors / mask.sum():.2%}"
        )
    for a, b, title in ((0, 1, "20 <-> 30"), (1, 2, "30 <-> no passing")):
        pair = [i for i in wrong if {int(labels[i]), int(predictions[i])} == {a, b}]
        print(f"\n{title}: {len(pair)} errors")
        print("  by track:", dict(Counter(str(groups[i]) for i in pair).most_common()))
        print("  by kind: ", dict(Counter(kinds[i] for i in pair).most_common()))
        print("  by size: ", sorted(int(sides[i]) for i in pair))
        if (a, b) == (0, 1):
            print(
                "  share of digit box changed by the corruption:",
                np.round(sorted(covered[pair]), 2).tolist(),
            )
    zero = np.flatnonzero(labels == 0)
    print("\nClass 0 errors per track (errors / frames):")
    for track in sorted(set(groups[zero])):
        rows = zero[groups[zero] == track]
        print(f"  {track}: {int((predictions[rows] != 0).sum())} / {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
