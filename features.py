"""Feature extraction shared by training and prediction (deterministic).

Every image is resized to a 48x48 BGR canvas (`resize`), then turned into named feature
blocks (BLOCKS, with lengths DIMS):
  C  red/blue chromaticity on an 8x8 grid               (128)
  A  HOG of the inner crop, global contrast-normalised  (1764)
  B  HOG of a tighter inner crop, locally normalised    (1764)
  L  uniform-LBP histograms of the centre               (236)
  U  HOG of the U and V colour channels                 (3528)
  H  circular hue/saturation on an 8x8 grid             (192)
digit_model/ registers two more blocks, D and N, for the 20 vs 30 km/h digit evidence.
"""

from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
S = 48  # side of the square canvas every image is resized to
# HOG on a 48x48 image: 12x12 blocks, 6x6 stride and cells, 9 orientation bins -> 1764 values.
HOG = cv2.HOGDescriptor((48, 48), (12, 12), (6, 6), (6, 6), 9)


def to_bgr(im):
    """Validate an image and convert it to contiguous, 8-bit BGR."""
    if im is None or not isinstance(im, np.ndarray) or im.size == 0:
        raise ValueError("Unreadable/empty image")
    if im.dtype == np.uint16:
        im = (im / 257).astype(np.uint8)
    elif im.dtype != np.uint8:
        if not np.isfinite(im).all():
            raise ValueError("Image contains non-finite values")
        if np.issubdtype(im.dtype, np.floating) and im.max() <= 1:
            im = im * 255
        im = np.clip(im, 0, 255).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.ndim == 3 and im.shape[2] == 1:
        im = cv2.cvtColor(im[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    elif im.ndim != 3 or im.shape[2] != 3:
        raise ValueError("Unsupported channel layout")
    return np.ascontiguousarray(im)


def read_image(path):
    """Decode a file to BGR using the shared training/inference policy."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return to_bgr(im)


def resize(im):
    """The 48x48 canvas: INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    im = to_bgr(im)
    return cv2.resize(
        im,
        (48, 48),
        interpolation=cv2.INTER_AREA if min(im.shape[:2]) > 48 else cv2.INTER_LINEAR,
    )


def local_norm(g, sigma):
    """Local contrast normalisation of grey image `g`: subtract the Gaussian-blurred local
    mean, divide by the local standard deviation (both at scale `sigma`), map to 0-255.
    Removes uneven lighting while keeping edges."""
    g = g.astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), sigma)
    s = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), sigma)) + 8.0
    return np.clip(d / s * 40 + 128, 0, 255).astype(np.uint8)


def chroma(im):
    """Block C (128 values): how much redder / bluer than the other channels each pixel is,
    normalised by brightness, averaged on an 8x8 grid (red rims vs blue signs)."""
    f = im.astype(np.float32) + 1
    b, g, r = (f[..., 0], f[..., 1], f[..., 2])
    s = b + g + r
    return np.concatenate(
        [
            cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel() * 3
            for m in ((r - np.maximum(g, b)) / s, (b - np.maximum(g, r)) / s)
        ]
    )


def inner(im, frac, mode):
    """HOG (1764 values) of the sign with a `frac` border cropped off each side (the rim and
    background), scaled back to 48x48 and converted to grey. `mode` "std" normalises the
    contrast of the whole crop; "ln" uses local_norm. Blocks A and B."""
    c = int(round(S * frac))
    g = cv2.cvtColor(
        cv2.resize(im[c: S - c, c: S - c], (S, S),
                   interpolation=cv2.INTER_CUBIC),
        cv2.COLOR_BGR2GRAY,
    )
    if mode == "std":
        f = g.astype(np.float32)
        g = np.clip((f - f.mean()) / (f.std() + 5) *
                    40 + 128, 0, 255).astype(np.uint8)
    elif mode == "ln":
        g = local_norm(g, 4)
    else:
        raise ValueError(f"Unsupported normalization: {mode}")
    return HOG.compute(g).ravel()


# Uniform LBP: an 8-neighbour code is "uniform" if its circular bit pattern has at most two
# 0/1 transitions. There are 58 such codes (all-0, all-1, and 7 run lengths x 8 rotations);
# LUT maps each to its own bin 0-57 and every other code to the shared bin 58 (59 bins).
LUT = np.full(256, 58, np.uint8)
j = 0
for c in range(256):
    bb = [c >> i & 1 for i in range(8)]
    if sum((bb[i] != bb[(i + 1) % 8] for i in range(8))) <= 2:
        LUT[c] = j
        j += 1
assert j == 58


def lbp(g):
    """Uniform LBP histograms (59 bins) of the four quadrants of grey image `g`. A neighbour
    contributes a 1 bit when it is >= the centre pixel, clockwise from the top-left."""
    center = g[1:-1, 1:-1]
    bits = []
    for dy, dx in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]:
        bits.append(
            g[1 + dy: g.shape[0] - 1 + dy, 1 + dx: g.shape[1] - 1 + dx] >= center
        )
    code = sum((bits[i].astype(np.uint16) << i for i in range(8)))
    labels = LUT[code]
    out = []
    for rows in np.array_split(np.arange(labels.shape[0]), 2):
        for cols in np.array_split(np.arange(labels.shape[1]), 2):
            h = np.bincount(labels[np.ix_(rows, cols)].ravel(), minlength=59).astype(
                np.float32
            )
            out.extend(h / max(h.sum(), 1))
    return np.array(out, np.float32)


def texture(im):
    """Block L (236 values): uniform-LBP texture of the central 28x28 region, where the
    sign's symbol or digits are."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return lbp(cv2.resize(g[10:38, 10:38], (48, 48), interpolation=cv2.INTER_CUBIC))


def hue(im):
    """Block H (192 values): hue as a saturation-weighted point on the colour circle
    (s*cos, s*sin) plus saturation itself, each averaged on an 8x8 grid."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[..., 0] / 180.0
    s = hsv[..., 1] / 255.0

    # Hue is circular (0 and 0.98 are nearly the same colour), so use cos/sin weighted by s.
    planes = [s * np.cos(2 * np.pi * h), s * np.sin(2 * np.pi * h), s]
    return np.concatenate(
        [cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel()
         for m in planes]
    )


def pictogram(im):
    """Block P (158 values, phase 2 gate only): the dark symbol inside the sign. Pixels whose
    HSV value (max of B, G, R) is below an Otsu threshold inside the interior crop are the
    black ink; the red rim and the white field are both bright in V, so only the pictogram
    survives. Returns its 12x12 occupancy map, centroid, spread, log aspect ratio, fill,
    component count and log-scaled Hu moments. Separates priority-at-intersection (tall
    vertical cross, centred) from uneven road (wide horizontal bumps, low in the triangle),
    which share shape and colours."""
    crop = im[12:42, 9:39]
    v = crop.max(axis=2)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (v < t).astype(np.float32)
    small = cv2.resize(mask, (12, 12), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(mask)
    stats, hu = np.zeros(7, np.float32), np.zeros(7, np.float32)
    if len(xs) >= 3:
        h, w = mask.shape
        n, _ = cv2.connectedComponents(mask.astype(np.uint8))
        stats = np.array([ys.mean() / h, xs.mean() / w, ys.std() / h, xs.std() / w,
                          np.log((np.ptp(xs) + 1) / (np.ptp(ys) + 1)), mask.mean(),
                          min(n - 1, 8) / 8], np.float32)
        m = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
        hu = (-np.sign(m) * np.log10(np.abs(m) + 1e-12) / 10).astype(np.float32)
    return np.concatenate([small.ravel(), stats, hu])


def stack(blocks, names):
    """Concatenate blocks in the fitted member order, never set order."""
    return np.concatenate([blocks[n] for n in names], axis=-1).astype(
        np.float32, copy=False
    )


# Which member uses which blocks: inference.SPECS.
BLOCKS = {
    "C": chroma,
    "A": lambda im: inner(im, 0.20, "std"),
    "B": lambda im: inner(im, 0.25, "ln"),
    "L": texture,
    # U: HOG of the U and V chroma channels of YUV (colour edges), 2 x 1764 values.
    "U": lambda im: np.concatenate(
        [
            HOG.compute(channel).ravel()
            for channel in cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2YUV))[1:]
        ]
    ),
    "H": hue,
    "P": lambda im: pictogram(im),
}
DIMS = {"C": 128, "A": 1764, "B": 1764, "L": 236, "U": 3528, "H": 192, "P": 158}


def extract_blocks(image_bgr, needed=None):
    """Resize `image_bgr` to the 48x48 canvas and compute the blocks `needed` (default: all),
    each checked to be a finite float32 vector of length DIMS[name]."""
    names = list(BLOCKS if needed is None else needed)
    image = resize(image_bgr)
    blocks = {}
    for name in names:
        if name not in BLOCKS:
            raise ValueError(f"Unsupported T1 feature block: {name}")
        values = np.asarray(BLOCKS[name](image), np.float32)
        if values.shape != (DIMS[name],) or not np.isfinite(values).all():
            raise ValueError(f"Invalid feature block: {name}")
        blocks[name] = values
    return blocks
