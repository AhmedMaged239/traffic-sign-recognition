"""Turn downloaded digit datasets into plain arrays for digit_model/data.py.

Standalone on purpose (numpy, cv2, scipy, Pillow only; no repo imports), so it can be run in
Python's isolated mode on files that came from the internet:

    .venv/bin/python -I digit_model/prepare.py external/digits

Expected downloads under <root>/raw/ (all MB-sized):
    svhn/train_32x32.mat        http://ufldl.stanford.edu/housenumbers/train_32x32.mat
    chars74k/EnglishFnt.tgz     https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/EnglishFnt.tgz
    fonts/*.ttf                 open road-sign-like fonts (Barlow, Overpass from google/fonts)
Outputs <root>/svhn.npz, fonts.npz (24x40 grey digit patches + digit labels) and renders.npz
(64x64 BGR synthetic speed-limit signs + their limits). Missing downloads are skipped.
"""

import io
import re
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

PATCH = (24, 40)  # width, height; must match digit_model/features.py


def svhn(raw, per_digit=2500, seed=0):
    """Up to `per_digit` SVHN house-number crops per digit, as grey 24x40 patches."""
    from scipy.io import loadmat

    data = loadmat(raw / "svhn" / "train_32x32.mat")
    images, digits = data["X"], data["y"].ravel() % 10  # label 10 means digit 0
    rng = np.random.default_rng(seed)
    patches, labels = [], []
    for digit in range(10):
        chosen = rng.permutation(np.flatnonzero(digits == digit))[:per_digit]
        for index in chosen:
            grey = cv2.cvtColor(
                np.ascontiguousarray(images[..., index]), cv2.COLOR_RGB2GRAY
            )
            # The labelled digit is centred; side columns hold neighbouring digits.
            patches.append(
                cv2.resize(grey[:, 6:26], PATCH, interpolation=cv2.INTER_CUBIC)
            )
            labels.append(digit)
    return {"patches": np.asarray(patches, np.uint8), "digits": np.asarray(labels)}


def glyph_patch(mask):
    """Place a glyph mask (True = ink) into a white 24x40 patch, filling the 20x32 centre as the
    tens digit of a real sign does."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    glyph = (
        mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
    )
    glyph = cv2.resize(glyph, (20, 32), interpolation=cv2.INTER_AREA)
    patch = np.full((PATCH[1], PATCH[0]), 255, np.uint8)
    patch[4:36, 2:22] = 255 - glyph
    return patch


def chars74k_fonts(raw):
    """Every Chars74K computer-font digit (Sample001-010), as 24x40 patches."""
    patches, labels = [], []
    with tarfile.open(raw / "chars74k" / "EnglishFnt.tgz") as archive:
        for member in archive:  # read in memory; nothing is extracted to disk
            match = re.search(r"Sample0(0[1-9]|10)/img\d+-\d+\.png$", member.name)
            if not match or not member.isfile():
                continue
            image = cv2.imdecode(
                np.frombuffer(archive.extractfile(member).read(), np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            patch = None if image is None else glyph_patch(image < 128)
            if patch is not None:
                patches.append(patch)
                labels.append(int(match[1]) - 1)  # Sample001 is the digit 0
    return {"patches": np.asarray(patches, np.uint8), "digits": np.asarray(labels)}


def digit_mask(font, digit, height):
    """uint8 ink mask (0/255) of one digit in `font`, cropped to its ink."""
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (height * 3, height * 3), 0)
    ImageDraw.Draw(canvas).text((height, height // 2), str(digit), fill=255, font=font)
    mask = np.asarray(canvas) > 96
    ys, xs = np.nonzero(mask)
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255


def render_sign(font, limit, rng, size=192):
    """A synthetic round speed-limit sign with GTSRB-like proportions (10% border, red ring,
    digits about 0.45 of the diameter high and 0.6 as wide as they are tall)."""
    background = rng.uniform(20, 230, 3)
    image = np.empty((size, size, 3), np.float32)
    image[:] = background + rng.normal(0, 12, (size, size, 3))
    ramp = np.linspace(-1, 1, size)[None, :, None] * rng.uniform(-40, 40)
    image = np.clip(image + ramp, 0, 255).astype(np.uint8)
    centre = (int(size / 2 + rng.uniform(-6, 6)), int(size / 2 + rng.uniform(-6, 6)))
    radius = size * rng.uniform(0.36, 0.42)
    red = (
        int(rng.uniform(20, 70)),
        int(rng.uniform(15, 60)),
        int(rng.uniform(140, 230)),
    )
    white = tuple(
        int(v) for v in rng.uniform(190, 255) + rng.uniform(-10, 10, 3).clip(-10, 0)
    )
    cv2.circle(image, centre, int(radius), red, -1, cv2.LINE_AA)
    cv2.circle(
        image, centre, int(radius * rng.uniform(0.74, 0.80)), white, -1, cv2.LINE_AA
    )
    height = int(2 * radius * rng.uniform(0.41, 0.47))
    width = int(height * rng.uniform(0.56, 0.64))
    gap = int(height * rng.uniform(0.05, 0.12))
    text = str(limit)
    left = (
        centre[0]
        - (len(text) * width + (len(text) - 1) * gap) // 2
        + int(rng.uniform(-3, 3))
    )
    top = centre[1] - height // 2 + int(rng.uniform(-3, 3))
    ink = rng.uniform(5, 70)
    for position, digit in enumerate(text):
        mask = (
            cv2.resize(
                digit_mask(font, digit, 160),
                (width, height),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)[..., None]
            / 255
        )
        x = left + position * (width + gap)
        region = image[top : top + height, x : x + width].astype(np.float32)
        image[top : top + height, x : x + width] = (
            region * (1 - mask) + ink * mask
        ).astype(np.uint8)
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(1.0, 3.0))
    return cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)


def renders(raw, per_font=120, seed=0, limits=(20, 30, 50, 60, 70, 80)):
    """Synthetic signs per font in raw/fonts: `per_font` each of 20 and 30, a quarter as
    many of every other limit."""
    from PIL import ImageFont

    rng = np.random.default_rng(seed)
    images, labels = [], []
    for path in sorted((raw / "fonts").glob("*.ttf")):
        font = ImageFont.truetype(io.BytesIO(path.read_bytes()), 160)
        for limit in limits:
            count = per_font if limit in (20, 30) else per_font // 4
            for _ in range(count):
                images.append(render_sign(font, limit, rng))
                labels.append(limit)
    return {"images": np.asarray(images, np.uint8), "limits": np.asarray(labels)}


def main(argv):
    """Build every dataset whose download is present; argv[1] is the root folder."""
    root = Path(argv[1] if len(argv) > 1 else "external/digits")
    raw = root / "raw"
    jobs = {
        "svhn": (raw / "svhn" / "train_32x32.mat", svhn),
        "fonts": (raw / "chars74k" / "EnglishFnt.tgz", chars74k_fonts),
        "renders": (raw / "fonts", renders),
    }
    for name, (needed, build) in jobs.items():
        if not needed.exists() or (needed.is_dir() and not any(needed.glob("*.ttf"))):
            print(f"Skipping {name}: {needed} is missing")
            continue
        arrays = build(raw)
        np.savez_compressed(root / f"{name}.npz", **arrays)
        print(
            f"Wrote {root / name}.npz: "
            + ", ".join(f"{k} {v.shape}" for k, v in arrays.items())
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
