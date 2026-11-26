#!/usr/bin/env bash
# Linux/macOS twin of run_grader.bat: clone the committed repo -> fresh venv -> pip install req.txt
# -> "python predict.py --input-dir ... --output-csv predictions.csv" -> check the CSV.
# Usage (from anywhere): bash test/run_grader.sh
set -euo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$TEST_DIR/.." && pwd)"
WORK="${TMPDIR:-/tmp}/grader_dry_run"
IMAGES="$TEST_DIR/sample_images"
PYTHON="${PYTHON:-python3}"
trap 'echo; echo "DRY RUN FAILED at the step above."' ERR

echo "[1/5] Cloning the committed repository into $WORK/repo"
rm -rf "$WORK"
git clone --quiet "$REPO" "$WORK/repo"
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "WARNING: you have uncommitted changes; the grader and this test only see committed files."
fi

echo "[2/5] Creating a fresh virtual environment"
"$PYTHON" -m venv "$WORK/venv"
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
python -m pip install --quiet --upgrade pip

echo "[3/5] Installing req.txt"
cd "$WORK/repo"
if [ -f req.txt ]; then
    python -m pip install --quiet -r req.txt
else
    echo "WARNING: req.txt is missing, falling back to requirements.txt"
    python -m pip install --quiet -r requirements.txt
fi

echo "[4/5] python predict.py --input-dir \"$IMAGES\" --output-csv predictions.csv"
python predict.py --input-dir "$IMAGES" --output-csv predictions.csv

echo "[5/5] Checking predictions.csv"
python "$TEST_DIR/check_predictions.py" "$IMAGES" predictions.csv "$TEST_DIR/expected.csv"

echo
echo "DRY RUN OK. Output: $WORK/repo/predictions.csv"
