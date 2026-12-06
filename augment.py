"""Training-time augmentation (never used by predict.py).

Two kinds of copies are made from each training image:
  * corruption copies imitating the Training Set's own corruptions
    (occluders, glare, haze, warps, pixelation, specks, dark/blur);
  * jitter copies with small rotation/scale/shift, brightness/contrast and blur.
Class 0 (20 km/h, only 7 tracks) gets the most copies. Every copy remembers its source
image so callers can restrict augmentation to the rows a model is actually fit on.
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from inference import image_blocks

CORRUPT_COPIES = {0: 6, 1: 2, 2: 2, 3: 2, 4: 2}
JITTER_COPIES = {0: 10, 1: 2, 2: 2, 3: 2, 4: 2}
# Optional extra copies shrunk to distant-sign size, where most validation errors are.
SHRINK_COPIES = {0: 6, 1: 2, 2: 1, 3: 1, 4: 1}


def _poly(rng, h, w, n_min=3, n_max=6, scale=0.5):
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    n = rng.integers(n_min, n_max + 1)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = rng.uniform(0.1, scale, n) * min(h, w)
    return np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1).astype(np.int32)


def occlude(im, rng):
    out = im.copy()
    h, w = im.shape[:2]
    for _ in range(rng.integers(1, 4)):
        col = tuple(int(v) for v in rng.integers(0, 45, 3))
        if rng.random() < 0.3:  # scribble strokes
            p = _poly(rng, h, w, 2, 4, 0.7)
            cv2.polylines(out, [p], False, col, int(max(1, rng.uniform(0.03, 0.08) * min(h, w))))
        else:
            cv2.fillPoly(out, [_poly(rng, h, w)], col)
    return out


def glare(im, rng):
    h, w = im.shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 6)):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        ax = (int(rng.uniform(0.03, 0.25) * w) + 1, int(rng.uniform(0.02, 0.12) * h) + 1)
        cv2.ellipse(layer, c, ax, rng.uniform(0, 180), 0, 360, rng.uniform(0.5, 1.0), -1)
    layer = cv2.GaussianBlur(layer, (0, 0), max(0.5, 0.03 * min(h, w)))[..., None]
    return np.clip(im * (1 - layer) + 255 * layer, 0, 255).astype(np.uint8)


def haze(im, rng):
    h, w = im.shape[:2]
    a = rng.uniform(0.2, 0.65)
    if rng.random() < 0.5:  # spatially varying veil
        g = np.linspace(0, 1, w)[None, :] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None]
        a = a * (0.4 + 0.6 * np.broadcast_to(g, (h, w)))[..., None]
    tone = rng.uniform(180, 255)
    return np.clip(im * (1 - a) + tone * a, 0, 255).astype(np.uint8)


def warp(im, rng):
    h, w = im.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    k = max(3, int(0.25 * min(h, w)) | 1)
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (k, k), 0)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (k, k), 0)
    amp = rng.uniform(0.03, 0.08) * min(h, w)
    dx *= amp / (np.abs(dx).max() + 1e-6)
    dy *= amp / (np.abs(dy).max() + 1e-6)
    return cv2.remap(im, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pixelate(im, rng):
    h, w = im.shape[:2]
    f = rng.uniform(0.25, 0.6)
    small = cv2.resize(im, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def specks(im, rng):
    out = im.copy()
    h, w = im.shape[:2]
    for _ in range(rng.integers(5, 40)):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        r = max(1, int(rng.uniform(0.01, 0.035) * min(h, w)))
        v = int(rng.uniform(190, 255))
        cv2.ellipse(out, c, (r, max(1, int(r * rng.uniform(1, 2.5)))), rng.uniform(0, 180), 0, 360,
                    (v, v, v), -1)
    return out


def dark_blur(im, rng):
    out = cv2.convertScaleAbs(im, alpha=rng.uniform(0.25, 0.7), beta=0) if rng.random() < 0.5 else im
    return cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.6) * min(im.shape[:2]) / 48)


OPS = (occlude, glare, haze, warp, pixelate, specks, dark_blur)
OP_PROBS = (0.28, 0.14, 0.14, 0.06, 0.14, 0.12, 0.12)


def corrupt(im, rng):
    """Apply one or two corruption types, matching the kinds found in the Training Set."""
    out = im
    for i in rng.choice(len(OPS), size=rng.integers(1, 3), replace=False, p=OP_PROBS):
        out = OPS[i](out, rng)
    return out


def jitter(im, rng):
    """Small geometric + photometric jitter on the raw image (before the shared 48x48 resize)."""
    h, w = im.shape[:2]
    s = min(h, w) / 48.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    M[:, 2] += rng.uniform(-2, 2, 2) * s
    out = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.8, 1.2), beta=rng.uniform(-20, 20))
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.0))
    return out


def broad(im, rng):
    """A wider jitter (used instead of `jitter` with --broad-copies): larger rotation, zoom and
    bounding-box shift, a photometric change, then sometimes a capture artefact (JPEG, noise,
    blur or low resolution) and sometimes one of the Training Set's corruptions. Its ranges
    deliberately leave out motion blur and rotations beyond 15 degrees, which the stress suite
    keeps as held-out shifts."""
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), rng.uniform(0.85, 1.15))
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * np.array([w, h])
    out = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.6:
        f = out.astype(np.float32) / 255
        f = f ** np.exp(rng.uniform(-0.5, 0.5))
        f = (f - f.mean()) * np.exp(rng.uniform(-0.3, 0.3)) + f.mean()
        f = f * (1 + rng.uniform(-0.12, 0.12, 3))
        out = np.clip(f * 255, 0, 255).astype(np.uint8)
    kind = rng.choice(5, p=(0.3, 0.2, 0.15, 0.15, 0.2))
    s = min(h, w) / 48.0
    if kind == 1:
        ok, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 91))])
        out = cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else out
    elif kind == 2:
        out = np.clip(out + rng.normal(0, rng.uniform(3, 12), out.shape), 0, 255).astype(np.uint8)
    elif kind == 3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5) * s)
    elif kind == 4:
        factor = rng.uniform(18, 32) / min(h, w)
        if factor < 1:
            out = cv2.resize(out, (max(1, round(w * factor)), max(1, round(h * factor))),
                             interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:
        out = corrupt(out, rng)
    return out


# Set by train.py --broad-copies: the jitter copies use `broad` instead of `jitter`.
JITTER = {"fn": jitter, "skip": ()}  # "skip": classes that keep `jitter`


def shrink(im, rng):
    """Downscale to the size of a distant sign (25-34 px on the short side)."""
    h, w = im.shape[:2]
    factor = rng.uniform(25, 34) / min(h, w)
    if factor >= 1:
        return im
    return cv2.resize(im, (max(1, round(w * factor)), max(1, round(h * factor))),
                      interpolation=cv2.INTER_AREA)


def shrunk_copy(im, rng):
    """A distant-looking copy; corrupted four times out of five, like the Training Set."""
    out = shrink(im, rng)
    return corrupt(out, rng) if rng.random() < 0.8 else out


class Augmented(NamedTuple):
    """Augmented copies as a lightweight view: `blocks` is shared and never copied; `rows`
    selects the copies in this view, with their `labels` and source track `groups`."""
    blocks: dict
    rows: np.ndarray
    labels: np.ndarray
    groups: np.ndarray

    def stacked(self, names, mask=None):
        """Feature blocks `names` for this view's copies (optionally only where `mask`)."""
        rows = self.rows if mask is None else self.rows[mask]
        return {name: self.blocks[name][rows] for name in names}


def build_augmented(images, labels, groups, needed, seed=0, chunk=512, shrunk=False):
    """Return an `Augmented` view of all copies of `images`, or None if no copies are made.
    Every copy inherits its source image's label and track group. `shrunk=True` builds the
    SHRINK_COPIES set instead of the corruption/jitter set (independent random stream)."""
    rng = np.random.default_rng([seed, 1] if shrunk else seed)
    parts, sources = [], []
    batch, batch_src = [], []

    def flush():
        if batch:
            parts.append(image_blocks(batch, needed))
            sources.extend(batch_src)
            batch.clear()
            batch_src.clear()

    for i, (image, label) in enumerate(zip(images, labels)):
        if shrunk:
            for _ in range(SHRINK_COPIES[int(label)]):
                batch.append(shrunk_copy(image, rng))
                batch_src.append(i)
        else:
            for _ in range(CORRUPT_COPIES[int(label)]):
                batch.append(corrupt(image, rng))
                batch_src.append(i)
            for _ in range(JITTER_COPIES[int(label)]):
                fn = jitter if int(label) in JITTER["skip"] else JITTER["fn"]
                batch.append(fn(image, rng))
                batch_src.append(i)
        if len(batch) >= chunk:
            flush()
    flush()
    if not parts:
        return None
    blocks = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    source = np.asarray(sources, dtype=np.int64)
    return Augmented(blocks, np.arange(len(source)), np.asarray(labels)[source],
                     np.asarray(groups)[source])


def merge(first, second):
    """One view over two sets of copies (either may be None)."""
    if first is None or second is None:
        return first if second is None else second
    blocks = {name: np.concatenate([first.blocks[name][first.rows],
                                    second.blocks[name][second.rows]]) for name in first.blocks}
    return Augmented(blocks, np.arange(len(first.rows) + len(second.rows)),
                     np.concatenate([first.labels, second.labels]),
                     np.concatenate([first.groups, second.groups]))


def select(augmented, keep_groups):
    """View of the copies whose source track is in `keep_groups` (None if there are none).
    Filtering by track enforces that a track's copies only go where the track itself goes."""
    if augmented is None:
        return None
    keep = np.isin(augmented.groups, np.asarray(sorted(keep_groups)))
    if not keep.any():
        return None
    return Augmented(augmented.blocks, augmented.rows[keep], augmented.labels[keep],
                     augmented.groups[keep])
