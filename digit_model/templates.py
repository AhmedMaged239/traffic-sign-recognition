"""Render the "2" and "3" templates for block "N" from open road-style fonts (training only).

Only the fonts' glyph shapes are used: no Training Set image or label is involved, so the
templates are fixed for every fold and carry no leakage.
"""

import io
from pathlib import Path

import cv2
import numpy as np

from digit_model.features import NCC_UPSAMPLE

# Where `python -m digit_model.fetch_fonts` puts the fonts (gitignored; training only).
FONT_DIR = Path(__file__).resolve().parent.parent / "external" / "digits" / "raw" / "fonts"
FONTS = ("Barlow-Medium.ttf", "Overpass-wght.ttf")  # OFL, from github.com/google/fonts
HEIGHTS = (12, 14, 16, 18)  # digit heights on the 48x48 canvas
WIDTH_FRACTION = 0.56       # digit width / height on German speed-limit signs


def glyph_mask(font_bytes, character):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(io.BytesIO(font_bytes), 200)
    canvas = Image.new("L", (400, 400), 0)
    ImageDraw.Draw(canvas).text((100, 50), character, fill=255, font=font)
    mask = np.asarray(canvas) > 96
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)


def build_templates(font_dir):
    """{"2": [...], "3": [...]}: dark glyphs on a light margin, one per font and height."""
    templates = {}
    for character in ("2", "3"):
        templates[character] = []
        for name in FONTS:
            glyph = glyph_mask((Path(font_dir) / name).read_bytes(), character)
            for height in HEIGHTS:
                h = round(height * NCC_UPSAMPLE)
                ink = cv2.resize(glyph, (max(3, round(h * WIDTH_FRACTION)), h),
                                 interpolation=cv2.INTER_AREA)
                pad = round(2 * NCC_UPSAMPLE)
                template = np.ones((h + 2 * pad, ink.shape[1] + 2 * pad), np.float32)
                template[pad:-pad, pad:-pad] = 1 - ink
                templates[character].append(template)
    return templates
