"""Check that two model.zip files predict the same (e.g. a faster build vs the committed one).

    python tools/compare_models.py OLD.zip NEW.zip [--data-dir "Training Set"]
        [--external-zips IMAGES_ZIP LABELS_ZIP]

Prints, per image set, the label agreement, the largest probability difference and each
model's accuracy. Exits 1 if any label differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from features import read_image
from inference import load_model


def training_images(directory):
    paths = sorted(p for label in range(5) for p in (Path(directory) / str(label)).glob("*.png"))
    return [read_image(p) for p in paths], np.array([int(p.parent.name) for p in paths])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("Training Set"))
    parser.add_argument("--external-zips", nargs=2, type=Path, default=None)
    args = parser.parse_args(argv)
    old, new = load_model(args.old), load_model(args.new)
    sets = {"Training Set": training_images(args.data_dir)}
    if args.external_zips:
        from tools.stress import load_gtsrb_test

        sets["GTSRB test"] = load_gtsrb_test(*args.external_zips)
    differ = 0
    with threadpool_limits(limits=1):
        for name, (images, labels) in sets.items():
            p_old, p_new = old.predict_proba_images(images), new.predict_proba_images(images)
            l_old, l_new = p_old.argmax(axis=1), p_new.argmax(axis=1)
            changed = int((l_old != l_new).sum())
            differ += changed
            print(f"{name}: {len(labels)} images, labels differ on {changed}, "
                  f"max probability difference {np.abs(p_old - p_new).max():.3g}, "
                  f"accuracy old {np.mean(l_old == labels):.4f} new {np.mean(l_new == labels):.4f}",
                  flush=True)
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
