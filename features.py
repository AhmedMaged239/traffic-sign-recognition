"""Shared, deterministic T1 feature extraction for training and inference.

Every image is first resized to a 48x48 BGR canvas; each feature block is then a fixed-length
float32 vector computed from that canvas:

    C  128   red/blue chromaticity, 8x8 per channel          (chroma)
    A  1764  HOG of the inner crop, global contrast norm.     (inner, 20% margin)
    B  1764  HOG of the inner crop, local contrast norm.      (inner, 25% margin)
    L  236   uniform-LBP histograms of the centre             (texture)
    U  3528  HOG of the U and V colour channels               (yuv_hog)
    H  192   saturation-weighted circular hue, 8x8 per plane  (hue)

digit_model registers two more blocks at run time (D and N, see digit_model/__init__.py).
The fitted members depend on these exact values: any change here means retraining. Training
caches are keyed on this file's bytes, so editing it also invalidates them.
"""

from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
S = 48  # side of the shared square canvas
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
    """Resize to the 48x48 canvas: INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    im = to_bgr(im)
    return cv2.resize(
        im,
        (48, 48),
        interpolation=cv2.INTER_AREA if min(im.shape[:2]) > 48 else cv2.INTER_LINEAR,
    )


def local_norm(grey, sigma):
    """Local contrast normalisation: subtract the Gaussian-blurred mean, divide by the local
    standard deviation (+8), and map back to uint8 around 128."""
    grey = grey.astype(np.float32)
    detail = grey - cv2.GaussianBlur(grey, (0, 0), sigma)
    spread = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), sigma)) + 8.0
    return np.clip(detail / spread * 40 + 128, 0, 255).astype(np.uint8)


def chroma(im):
    """Return the 128-dimensional red/blue chromaticity block C.

    Per pixel, "redness" (r - max(g, b)) / (b + g + r) and "blueness" (b - max(g, r)) / (...),
    each averaged down to 8x8 and multiplied by 3. The +1 avoids dividing by zero.
    """
    pixels = im.astype(np.float32) + 1
    b, g, r = (pixels[..., 0], pixels[..., 1], pixels[..., 2])
    total = b + g + r
    return np.concatenate(
        [
            cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel() * 3
            for m in ((r - np.maximum(g, b)) / total, (b - np.maximum(g, r)) / total)
        ]
    )


def inner(im, frac, mode):
    """Extract 1,764 HOG values from a normalized inner crop.

    The crop drops a margin of `frac` of the side on every edge (mostly the sign's border and
    background), is enlarged back to 48x48 and contrast-normalised: "std" uses the crop's
    global mean and standard deviation, "ln" uses local_norm.
    """
    margin = round(S * frac)
    grey = cv2.cvtColor(
        cv2.resize(
            im[margin : S - margin, margin : S - margin],
            (S, S),
            interpolation=cv2.INTER_CUBIC,
        ),
        cv2.COLOR_BGR2GRAY,
    )
    if mode == "std":
        values = grey.astype(np.float32)
        grey = np.clip(
            (values - values.mean()) / (values.std() + 5) * 40 + 128, 0, 255
        ).astype(np.uint8)
    elif mode == "ln":
        grey = local_norm(grey, 4)
    else:
        raise ValueError(f"Unsupported normalization: {mode}")
    return HOG.compute(grey).ravel()


def _uniform_lbp_lut():
    """Map each 8-bit LBP code to its histogram bin.

    A code is "uniform" if its circular bit pattern has at most two 0/1 transitions. There
    are 58 such codes (all zeros, all ones, and 7 run lengths of ones x 8 rotations); each
    gets its own bin 0-57, numbered in code order. Every other code shares bin 58.
    """
    lut = np.full(256, 58, np.uint8)
    next_bin = 0
    for code in range(256):
        bits = [code >> i & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[code] = next_bin
            next_bin += 1
    assert next_bin == 58
    return lut


LUT = _uniform_lbp_lut()


def lbp(g):
    """Compute the original four-cell, 59-bin uniform LBP histograms.

    Each pixel's code has bit i set when neighbour i (clockwise from the top-left) is at least
    as bright as the pixel. Codes are binned by LUT and histogrammed per image quadrant; each
    histogram is normalised to sum to 1.
    """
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
            g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= center
        )
    code = sum(bits[i].astype(np.uint16) << i for i in range(8))
    labels = LUT[code]
    out = []
    for rows in np.array_split(np.arange(labels.shape[0]), 2):
        for cols in np.array_split(np.arange(labels.shape[1]), 2):
            histogram = np.bincount(
                labels[np.ix_(rows, cols)].ravel(), minlength=59
            ).astype(np.float32)
            out.extend(histogram / max(histogram.sum(), 1))
    return np.array(out, np.float32)


def texture(im):
    """Return the 236-dimensional center-texture block L."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return lbp(cv2.resize(g[10:38, 10:38], (48, 48), interpolation=cv2.INTER_CUBIC))


def hue(im):
    """Return the 192-dimensional circular hue block H.

    Hue is an angle (0 and 0.98 of a turn are nearly the same colour), so it is encoded as
    (s cos, s sin) of the angle, weighted by saturation s, plus s itself.
    """
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[..., 0] / 180.0
    s = hsv[..., 1] / 255.0
    planes = [s * np.cos(2 * np.pi * h), s * np.sin(2 * np.pi * h), s]
    return np.concatenate(
        [cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel() for m in planes]
    )


def yuv_hog(im):
    """Return the 3,528-dimensional block U: HOG of the U and V channels of YUV."""
    return np.concatenate(
        [
            HOG.compute(channel).ravel()
            for channel in cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2YUV))[1:]
        ]
    )


def stack(blocks, names):
    """Concatenate blocks in the fitted member order, never set order."""
    return np.concatenate([blocks[n] for n in names], axis=-1).astype(
        np.float32, copy=False
    )


BLOCKS = {
    "C": chroma,
    "A": lambda im: inner(im, 0.20, "std"),
    "B": lambda im: inner(im, 0.25, "ln"),
    "L": texture,
    "U": yuv_hog,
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
