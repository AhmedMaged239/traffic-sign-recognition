"""Distribution-shift stress suite (evaluation only; never imported by predict.py).

Each shift maps a raw BGR image (before the shared 48x48 resize) to a shifted image. Shifts are
applied only to held-out images, never to training rows. The randomness of a shift is seeded
by (shift index, image index), so every run, fold and model sees the same shifted images.

Families, each at two severities:
  jpeg, lowres, noise, blur, motion, crop (bounding-box shift and scale), rot, photo
  (gamma, contrast, colour cast), heavy (the Training Set's own corruption types, chained),
  chain (two or three random shifts from the families above).
"""

from __future__ import annotations

import cv2
import numpy as np

import augment


def _scale(im):
    return min(im.shape[:2]) / 48.0


def jpeg(quality):
    def apply(im, rng):
        ok, data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else im
    return apply


def lowres(side):
    """Downscale so the short side is `side` px (if it is larger); stays small."""
    def apply(im, rng):
        h, w = im.shape[:2]
        f = side / min(h, w)
        if f >= 1:
            return im
        return cv2.resize(im, (max(1, round(w * f)), max(1, round(h * f))),
                          interpolation=cv2.INTER_AREA)
    return apply


def noise(sigma):
    def apply(im, rng):
        return np.clip(im + rng.normal(0, sigma, im.shape), 0, 255).astype(np.uint8)
    return apply


def blur(sigma):
    def apply(im, rng):
        return cv2.GaussianBlur(im, (0, 0), sigma * _scale(im))
    return apply


def motion(length):
    def apply(im, rng):
        n = max(3, int(round(length * _scale(im))) | 1)
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2] = 1
        rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rot, (n, n))
        return cv2.filter2D(im, -1, kernel / max(kernel.sum(), 1e-6))
    return apply


def crop(shift, zoom):
    """Bounding box moved by up to `shift` of the size and scaled by 1 +/- `zoom`."""
    def apply(im, rng):
        h, w = im.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, rng.uniform(1 - zoom, 1 + zoom))
        m[:, 2] += rng.uniform(-shift, shift, 2) * np.array([w, h])
        return cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return apply


def rot(degrees):
    def apply(im, rng):
        h, w = im.shape[:2]
        angle = rng.uniform(degrees / 2, degrees) * rng.choice((-1, 1))
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        return cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return apply


def photo(strength):
    """Gamma, contrast and a per-channel colour cast."""
    def apply(im, rng):
        f = im.astype(np.float32) / 255
        f = f ** np.exp(rng.uniform(-strength, strength))
        f = (f - f.mean()) * np.exp(rng.uniform(-strength, strength) / 2) + f.mean()
        f = f * (1 + rng.uniform(-strength, strength, 3) / 3)
        return np.clip(f * 255, 0, 255).astype(np.uint8)
    return apply


def heavy(count):
    """`count` corruptions of the Training Set's own kinds, chained."""
    def apply(im, rng):
        out = im
        for i in rng.choice(len(augment.OPS), size=count, replace=False, p=augment.OP_PROBS):
            out = augment.OPS[i](out, rng)
        return out
    return apply


BASE = {
    "jpeg_70": jpeg(70), "jpeg_40": jpeg(40),
    "lowres_28": lowres(28), "lowres_20": lowres(20),
    "noise_8": noise(8), "noise_16": noise(16),
    "blur_1": blur(1.0), "blur_2": blur(2.0),
    "motion_4": motion(4), "motion_8": motion(8),
    "crop_10": crop(0.10, 0.10), "crop_20": crop(0.20, 0.20),
    "rot_10": rot(10), "rot_20": rot(20),
    "photo_1": photo(0.4), "photo_2": photo(0.8),
    "heavy_2": heavy(2), "heavy_3": heavy(3),
}


def chain(count):
    names = sorted(BASE)

    def apply(im, rng):
        out = im
        for name in rng.choice(names, size=count, replace=False):
            out = BASE[name](out, rng)
        return out
    return apply


SHIFTS = {**BASE, "chain_2": chain(2), "chain_3": chain(3)}


def shifted(images, name, indices):
    """`images[i]` under shift `name` for every i in `indices` (deterministic per image)."""
    position = list(SHIFTS).index(name)
    return [SHIFTS[name](images[i], np.random.default_rng([position, int(i)]))
            for i in indices]


def load_gtsrb_test(images_zip, labels_zip):
    """The official GTSRB test images of our five classes, decoded like features.read_image.
    Evaluation only: these are never used for training."""
    import csv
    import io
    import zipfile

    from features import to_bgr

    mapping = {0: 0, 1: 1, 10: 2, 11: 3, 35: 4}
    with zipfile.ZipFile(labels_zip) as archive:
        rows = csv.DictReader(io.StringIO(archive.read("GT-final_test.csv").decode()),
                              delimiter=";")
        selected = [row for row in rows if int(row["ClassId"]) in mapping]
    images, labels = [], []
    with zipfile.ZipFile(images_zip) as archive:
        for row in selected:
            data = archive.read(f"GTSRB/Final_Test/Images/{row['Filename']}")
            images.append(to_bgr(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)))
            labels.append(mapping[int(row["ClassId"])])
    print(f"Loaded {len(images)} official GTSRB test images (evaluation only)", flush=True)
    return images, np.asarray(labels)
