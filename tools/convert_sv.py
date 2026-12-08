"""Re-save a model.zip with its support vectors stored in another dtype (no retraining).

    python tools/convert_sv.py IN.zip OUT.zip [--sv-dtype float16]

float16 rounds the support vectors (smaller file). Check the result against IN.zip with
tools/compare_models.py before using it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import load_model
from train import package_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sv-dtype", choices=("float32", "float16"), default="float16")
    args = parser.parse_args(argv)
    package_model(load_model(args.source), args.output, args.sv_dtype)
    load_model(args.output)
    print(f"{args.source}: {args.source.stat().st_size / 1e6:.1f} MB -> "
          f"{args.output}: {args.output.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
