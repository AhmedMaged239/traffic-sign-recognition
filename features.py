"""Shared, deterministic T1 feature extraction for training and inference."""
# General Note: INTER_AREA is better for downsampling, INTER_LINEAR for upsampling.

from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
S = 48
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
    """Use the original 48 x 48 canvas and interpolation decision."""
    im = to_bgr(im)
    return cv2.resize(
        im,
        (48, 48),
        interpolation=cv2.INTER_AREA if min(im.shape[:2]) > 48 else cv2.INTER_LINEAR,
    )


def local_norm(g, sigma):
    """Apply the original local contrast normalization."""
    g = g.astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), sigma)
    s = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), sigma)) + 8.0
    return np.clip(d / s * 40 + 128, 0, 255).astype(np.uint8)


def chroma(im):
    """Return the 128-dimensional red/blue chromaticity block C."""
    f = im.astype(np.float32) + 1
    # ..., means here all the dimensions of the array except the last one, which is the color channels (BGR).
    b, g, r = (f[..., 0], f[..., 1], f[..., 2])
    s = b + g + r
    return np.concatenate(
        [
            # ravel flattens the array, and *3 scales the values to a range of 0-3.
            cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel() * 3
            # it goes through the two channels (r and b)
            for m in ((r - np.maximum(g, b)) / s, (b - np.maximum(g, r)) / s)
        ]
    )


def inner(im, frac, mode):
    """Extract 1,764 HOG values from a normalized inner crop."""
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


LUT = np.full(256, 58, np.uint8)
j = 0
for c in range(256):
    bb = [c >> i & 1 for i in range(8)]
    if sum((bb[i] != bb[(i + 1) % 8] for i in range(8))) <= 2:
        LUT[c] = j
        j += 1
assert j == 58


# https://www.youtube.com/watch?v=wpAwdsubl1w

# The neighbors are arranged in clockwise order
# To know why we have 59 bins.
# First we have 58 bins for the uniform patterns, and then we have 1 bin for all the non-uniform patterns.
# The uniform patterns are the ones that have at most 2 transitions from 0 to 1 or from 1 to 0 in the circular binary pattern.
# To count the number of uniform patterns:
# 2 special cases: 1. All neighbors are 0, 2. All neighbors are 1
# The others will be first choosing the number of 1s in the pattern, which can be from 1 to 7 (7 cases)
# Then for each case, we can arrange the 1s in a circular pattern, which can be done in 8 ways (8 cases)
# So we have 2 + 7 * 8 = 58 uniform patterns
# A special bin is reserved for all the non-uniform patterns, which is the 59th bin.

# How does the neighbors get their values?
# if they are greater than or equal to the center pixel, they get a value of 1, otherwise they get a value of 0.


def lbp(g):
    """Compute the original four-cell, 59-bin uniform LBP histograms."""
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
    """Return the 236-dimensional center-texture block L."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return lbp(cv2.resize(g[10:38, 10:38], (48, 48), interpolation=cv2.INTER_CUBIC))


def hue(im):
    """Return the 192-dimensional circular hue block H."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[..., 0] / 180.0
    s = hsv[..., 1] / 255.0

    # Remember, the hue is a circular value so h = 0 and h = 0.98 is almost the same color although |h1 - h2| = 0.98.
    planes = [s * np.cos(2 * np.pi * h), s * np.sin(2 * np.pi * h), s]
    return np.concatenate(
        [cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel()
         for m in planes]
    )


def stack(blocks, names):
    """Concatenate blocks in the fitted member order, never set order."""
    return np.concatenate([blocks[n] for n in names], axis=-1).astype(
        np.float32, copy=False
    )


# T1 uses E2 = M0 + M1 + M4 + M2, plus the A/B/L specialist.
# U is required by M4; preserve the YUV-channel HOG calculation exactly.
BLOCKS = {
    "C": chroma,
    "A": lambda im: inner(im, 0.20, "std"),
    "B": lambda im: inner(im, 0.25, "ln"),
    "L": texture,
    "U": lambda im: np.concatenate(
        [
            HOG.compute(channel).ravel()
            for channel in cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2YUV))[1:]
        ]
    ),
    "H": hue,
}
DIMS = {"C": 128, "A": 1764, "B": 1764, "L": 236, "U": 3528, "H": 192}


def extract_blocks(image_bgr, needed=None):
    """Extract only the fitted graph's required blocks, as finite float32 vectors."""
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
