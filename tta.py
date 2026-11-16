"""Deterministic test-time views of a raw BGR image.

No randomness and no training-time imports, so this is safe for predict.py. A view takes the
decoded image (before the shared 48x48 resize) and returns an image of the same size.
"""

import cv2


def affine(im, scale=1.0, angle=0.0):
    """Zoom/rotate about the image centre; parameters stay inside augment.jitter's range."""
    h, w = im.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(im, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def median(im):
    """Remove small bright specks."""
    return cv2.medianBlur(im, 3)


def clahe(im):
    """Local contrast equalisation of lightness, for haze and darkness."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def blur(im):
    """Mild smoothing, for pixelation blocks."""
    return cv2.GaussianBlur(im, (0, 0), max(0.5, 0.02 * min(im.shape[:2])))


VIEWS = {
    "zoom_in": lambda im: affine(im, scale=1.08),
    "zoom_out": lambda im: affine(im, scale=0.93),
    "rot_pos": lambda im: affine(im, angle=6.0),
    "rot_neg": lambda im: affine(im, angle=-6.0),
    "median": median,
    "clahe": clahe,
    "blur": blur,
}
