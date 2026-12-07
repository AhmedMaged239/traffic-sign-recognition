"""Digit-patch features. Self-contained (cv2 + numpy) so features.py can register it."""

import cv2
import numpy as np

PATCH = (24, 40)  # width, height of the canonical digit patch
# Boxes (x0, y0, x1, y1) on the shared 48x48 sign canvas, measured on mean GTSRB signs.
TENS_BOX = (
    14,
    14,
    26,
    34,
)  # tens digit of a two-digit limit: the "2" of 20, the "3" of 30
MIDDLE_BOX = (21, 16, 29, 32)  # middle digit of a three-digit limit: the "2" of 120
HOG = cv2.HOGDescriptor(PATCH, (8, 8), (4, 4), (4, 4), 9)
DIM = 1620


def patch_from_sign(image48_bgr, box=TENS_BOX):
    """Grey digit patch cut from a sign already resized to 48x48."""
    x0, y0, x1, y1 = box
    grey = cv2.cvtColor(image48_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey[y0:y1, x0:x1], PATCH, interpolation=cv2.INTER_CUBIC)


def patch_features(patch):
    """Unsigned-gradient HOG of a locally normalised grey patch (polarity-invariant)."""
    g = patch.astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), 3.0)
    s = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 3.0)) + 8.0
    normalised = np.clip(d / s * 40 + 128, 0, 255).astype(np.uint8)
    return HOG.compute(normalised).ravel()


def digit_block(image48_bgr):
    """Feature block "D": the tens-digit patch of a 48x48 sign."""
    return patch_features(patch_from_sign(image48_bgr))


# ---- Block "N": font-template matching of the tens digit (no training data involved) ----
# Templates are rendered from open road-style fonts (see templates.py) and stored in the model,
# so prediction needs no font files. Chosen for speed: 16 templates, about 1.4 ms per image.
NCC_UPSAMPLE = 1.5
NCC_SEARCH = (
    8,
    8,
    30,
    40,
)  # x0, y0, x1, y1 on the 48x48 canvas: the tens digit and margin
N_DIM = 3


def ncc_block(image48_bgr, templates):
    """[best NCC with a "2", best NCC with a "3", their difference] over shifts and sizes."""
    grey = cv2.cvtColor(image48_bgr, cv2.COLOR_BGR2GRAY)
    side = round(48 * NCC_UPSAMPLE)
    big = cv2.resize(grey, (side, side), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )
    x0, y0, x1, y1 = (round(v * NCC_UPSAMPLE) for v in NCC_SEARCH)
    region = big[y0:y1, x0:x1]
    best = []
    for digit in ("2", "3"):
        scores = [
            cv2.minMaxLoc(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED))[1]
            for t in templates[digit]
        ]
        best.append(max(scores))
    values = np.array([best[0], best[1], best[1] - best[0]], np.float32)
    # A flat region (fully occluded or blank) gives NaN or inf correlations: treat as no match.
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
