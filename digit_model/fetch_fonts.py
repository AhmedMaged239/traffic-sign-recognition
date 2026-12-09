"""Download the two OFL fonts that block "N" renders its "2"/"3" templates from (about 420 KB).

    .venv/bin/python -m digit_model.fetch_fonts

They are only needed to train (the rendered templates are stored in model.zip). The files are
checked against fixed SHA-256 hashes, because the template cache key and the shipped model's
results depend on their exact bytes.
"""

from __future__ import annotations

import hashlib
import urllib.request

from digit_model.templates import FONT_DIR

BASE = "https://github.com/google/fonts/raw/main/ofl"
FONTS = {
    "Barlow-Medium.ttf": (f"{BASE}/barlow/Barlow-Medium.ttf",
                          "f8906f762cb73dca441da034bc363b2d8e2e68bc10d5c05e58717646c20cc4b4"),
    "Overpass-wght.ttf": (f"{BASE}/overpass/Overpass%5Bwght%5D.ttf",
                          "970717df17a7f9911dee45f60695d05bfa9d745fa0a11fc5c348371fa21f0073"),
}


def main():
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FONTS.items():
        path = FONT_DIR / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"{name}: present")
            continue
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name}: unexpected SHA-256 (the upstream file changed)")
        path.write_bytes(data)
        print(f"{name}: downloaded {len(data)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
