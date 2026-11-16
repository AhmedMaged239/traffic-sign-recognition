"""Digit-patch features. Self-contained (cv2 + numpy) so features.py can register it."""

import cv2
import numpy as np

PATCH = (24, 40)  # width, height of the canonical digit patch
# Boxes (x0, y0, x1, y1) on the shared 48x48 sign canvas, measured on mean GTSRB signs.
TENS_BOX = (14, 14, 26, 34)    # tens digit of a two-digit limit: the "2" of 20, the "3" of 30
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
