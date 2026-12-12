"""Phase 2 extension: classes 5 (Stop) and 6 (Uneven Road) added on top of the unchanged
5-class model.zip.

Two small models, stored together in ext7.zip:
  gate  "old sign" (0-4) / Stop / Uneven Road. RBF SVM on blocks C + H + A (red/blue chroma,
        hue/saturation, inner HOG): Stop is a red-filled octagon, Uneven Road a red-rimmed
        white triangle. Where P(5) or P(6) >= gate_tau, that class replaces model.zip's label.
  tri   3 (Priority at Intersection) vs 6 (Uneven Road). Both are white triangles with a red
        rim; only the black symbol differs, so it uses the symbol blocks A + B + L (two inner
        HOGs, centre LBP), like the SP specialist. Wherever the label so far is 3 or 6, it
        decides between them: 6 if P(6) >= tri_tau, else 3.
model.zip's predictions for 0-4 therefore change only where one of these two fires.

Train / evaluate (track-grouped CV) / save:
    python ext7.py --data-dir "Training Set" --output-zip ext7.zip [--base-preds base.npz]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from features import stack
from inference import MemorySafeScaler, image_blocks

EXT_PATH = Path(__file__).resolve().parent / "ext7.zip"
GATE_BLOCKS = ("C", "H", "A")
TRI_BLOCKS = ("A", "B", "L")
NEEDED = tuple(sorted(set(GATE_BLOCKS) | set(TRI_BLOCKS)))
OLD = 0  # gate label for "one of the original classes 0-4"


class Head:
    """Scale -> PCA -> RBF SVM (Platt probabilities, balanced class weights) on `blocks`."""

    def __init__(self, blocks, components=128):
        self.blocks, self.components = tuple(blocks), components

    def fit(self, blocks, y):
        X = stack(blocks, self.blocks)
        self.estimator = Pipeline([
            ("scale", MemorySafeScaler(copy=False)),
            ("pca", PCA(min(self.components, len(X) - 1), svd_solver="randomized",
                        random_state=0)),
            ("clf", SVC(C=10, kernel="rbf", gamma="scale", probability=True,
                        class_weight="balanced", random_state=0, cache_size=512)),
        ]).fit(X, y)
        self.classes_ = self.estimator.classes_
        return self

    def proba(self, blocks, label):
        """P(`label`) for every row of `blocks`."""
        column = list(self.classes_).index(label)
        return self.estimator.predict_proba(stack(blocks, self.blocks))[:, column]


def gate_labels(y):
    return np.where(y >= 5, y, OLD)


def fit_heads(blocks, y):
    gate = Head(GATE_BLOCKS).fit(blocks, gate_labels(y))
    tri_rows = np.flatnonzero(np.isin(y, (3, 6)))
    tri = Head(TRI_BLOCKS).fit({k: v[tri_rows] for k, v in blocks.items()}, y[tri_rows])
    return gate, tri


def combine(base, p5, p6, p_tri6, gate_tau, tri_tau):
    """Final 0-6 labels from model.zip's labels `base` and the two heads' probabilities."""
    labels = np.array(base, dtype=np.int64)
    fire = np.maximum(p5, p6) >= gate_tau
    labels[fire] = np.where(p5 >= p6, 5, 6)[fire]
    triangle = np.isin(labels, (3, 6))
    labels[triangle] = np.where(p_tri6 >= tri_tau, 6, 3)[triangle]
    return labels


class Extension:
    """What ext7.zip holds; `relabel` is what inference.predict_files calls."""

    def __init__(self, gate, tri, gate_tau, tri_tau):
        self.gate, self.tri, self.gate_tau, self.tri_tau = gate, tri, gate_tau, tri_tau

    def relabel(self, images, base):
        blocks = image_blocks(images, NEEDED)
        return combine(base, self.gate.proba(blocks, 5), self.gate.proba(blocks, 6),
                       self.tri.proba(blocks, 6), self.gate_tau, self.tri_tau)


def save_extension(extension, path):
    buffer = io.BytesIO()
    joblib.dump({"format_version": 1, "sklearn_version": sklearn.__version__,
                 "extension": extension}, buffer, compress=3)
    data = buffer.getvalue()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ext7.joblib", data)
        archive.writestr("ext7.sha256", hashlib.sha256(data).hexdigest() + "\n")


def load_extension(path=EXT_PATH):
    """Load ext7.zip with the same checks as inference.load_model."""
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["ext7.joblib", "ext7.sha256"]:
            raise ValueError("Expected ext7.joblib and ext7.sha256")
        data = archive.read("ext7.joblib")
        digest = archive.read("ext7.sha256").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Extension payload checksum mismatch")
    payload = joblib.load(io.BytesIO(data))
    if payload.get("format_version") != 1 or payload.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Unsupported extension artifact or scikit-learn version")
    return payload["extension"]


# ---------------------------------------------------------------------------------------
# Training and evaluation (not used by predict.py)
# ---------------------------------------------------------------------------------------


def load_all(directory, cache):
    """Blocks NEEDED, labels, track groups and "label/name" ids of Training Set/0-6."""
    from features import read_image

    directory = Path(directory)
    names, labels, groups = [], [], []
    for label in range(7):
        for path in sorted((directory / str(label)).glob("*.png")):
            match = re.fullmatch(r"(\d{5})_(\d{5})_(\d{5})", path.stem)
            if not match:
                raise ValueError(f"Cannot identify physical-sign track: {path}")
            names.append(f"{label}/{path.name}")
            labels.append(label)
            groups.append(f"{label}:{match[1]}:{match[2]}")
    names, labels, groups = np.array(names), np.array(labels), np.array(groups)
    if cache is not None and Path(cache).is_file():
        stored = np.load(cache)
        if np.array_equal(stored["names"], names):
            return {k: stored[k] for k in NEEDED}, labels, groups, names
    blocks = image_blocks([read_image(directory / n) for n in names], NEEDED)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, names=names, **blocks)
    return blocks, labels, groups, names


def oof_probabilities(blocks, y, groups, folds):
    """Track-grouped out-of-fold P(5), P(6) from the gate and P(6) from the 3-vs-6 head."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=0)

    def run(train, test):
        gate, tri = fit_heads({k: v[train] for k, v in blocks.items()}, y[train])
        test_blocks = {k: v[test] for k, v in blocks.items()}
        return test, gate.proba(test_blocks, 5), gate.proba(test_blocks, 6), \
            tri.proba(test_blocks, 6)

    p5, p6, pt = (np.zeros(len(y)) for _ in range(3))
    for test, a, b, c in Parallel(n_jobs=folds)(
            delayed(run)(train, test) for train, test in splitter.split(y, y, groups)):
        p5[test], p6[test], pt[test] = a, b, c
    return p5, p6, pt


def report(y, labels, title):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    print(f"\n{title}: weighted F1 {f1_score(y, labels, average='weighted'):.4f}")
    print(classification_report(y, labels, labels=np.arange(7), digits=4, zero_division=0))
    print(confusion_matrix(y, labels, labels=np.arange(7)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("Training Set"))
    parser.add_argument("--output-zip", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=Path(".cache/ext7_blocks.npz"))
    parser.add_argument("--base-preds", type=Path, default=None,
                        help="npz with model.zip's predictions (names, preds) for the CV report")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--gate-tau", type=float, default=None)
    parser.add_argument("--tri-tau", type=float, default=None)
    args = parser.parse_args(argv)

    blocks, y, groups, names = load_all(args.data_dir, args.cache)
    print(f"Loaded {len(y)} images; class counts {np.bincount(y).tolist()}; "
          f"{len(set(groups))} tracks", flush=True)
    gate_tau, tri_tau = args.gate_tau or 0.5, args.tri_tau or 0.5
    if args.folds:
        p5, p6, pt = oof_probabilities(blocks, y, groups, args.folds)
        if args.base_preds is not None:
            stored = np.load(args.base_preds)
            index = {n: i for i, n in enumerate(stored["names"])}
            base = stored["preds"][[index[n] for n in names]]
        else:  # no model.zip predictions: pretend it is perfect on 0-4 and says 3 for 5/6
            base = np.where(y < 5, y, 3)
        from sklearn.metrics import f1_score

        report(y, base, "model.zip alone (0-4 are in-sample: optimistic)")
        grid = [(g, t, f1_score(y, combine(base, p5, p6, pt, g, t), average="weighted"))
                for g in np.arange(0.3, 0.96, 0.05) for t in np.arange(0.2, 0.86, 0.05)]
        best = max(grid, key=lambda r: r[2])
        print(f"\nBest thresholds on OOF: gate_tau {best[0]:.2f}, tri_tau {best[1]:.2f}, "
              f"weighted F1 {best[2]:.4f}")
        if args.gate_tau is None:
            gate_tau = round(float(best[0]), 2)
        if args.tri_tau is None:
            tri_tau = round(float(best[1]), 2)
        final = combine(base, p5, p6, pt, gate_tau, tri_tau)
        report(y, final, f"model.zip + ext7 (OOF heads, gate_tau {gate_tau}, tri_tau {tri_tau})")
        old = y < 5
        print(f"0-4 images whose label changed: {(final[old] != base[old]).sum()} of {old.sum()}"
              f"; fixed {((final == y) & (base != y) & old).sum()}, "
              f"broken {((final != y) & (base == y) & old).sum()}")
    if args.output_zip is not None:
        gate, tri = fit_heads(blocks, y)
        save_extension(Extension(gate, tri, gate_tau, tri_tau), args.output_zip)
        print(f"Saved {args.output_zip} ({args.output_zip.stat().st_size / 1e6:.1f} MB), "
              f"gate_tau {gate_tau}, tri_tau {tri_tau}")


if __name__ == "__main__":
    # Run through the importable module so ext7.zip pickles ext7.Extension / ext7.Head, not
    # __main__.Extension (which predict.py could not unpickle).
    import ext7

    ext7.main()
