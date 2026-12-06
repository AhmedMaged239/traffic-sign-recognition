#!/usr/bin/env bash
# Run a k-fold experiment on one machine (e.g. a Codespace), P folds at a time.
# Usage: tools/run_folds.sh NAME "SEEDS" P [extra train.py args...]
#   e.g. tools/run_folds.sh broad0 "1 2 3" 3 --broad-copies --broad-skip 0
# Outputs: runs/NAME/s<seed>-f<fold>.npz and .log; a fold that dies (e.g. out of memory)
# is retried once with nothing else running.
set -uo pipefail
NAME=$1; SEEDS=$2; P=$3; shift 3
OUT=runs/$NAME; mkdir -p "$OUT"
python train.py --k-fold 5 --prepare-only --cache-dir .cache "$@" > "$OUT/prepare.log" 2>&1 || { tail "$OUT/prepare.log"; exit 1; }
export EXTRA="$*" OUT
one() {  # seed fold; EXTRA is split on spaces on purpose
  local f="$OUT/s$1-f$2"
  [ -f "$f.npz" ] && return 0
  # shellcheck disable=SC2086
  python train.py --k-fold 5 --seed "$1" --fold "$2" --fold-out "$f.npz" --cache-dir .cache \
    --stress --external-zips GTSRB_Final_Test_Images.zip GTSRB_Final_Test_GT.zip $EXTRA > "$f.log" 2>&1
}
export -f one
for s in $SEEDS; do for f in 1 2 3 4 5; do echo "$s $f"; done; done | xargs -P "$P" -L1 bash -c 'one "$0" "$1"'
for s in $SEEDS; do for f in 1 2 3 4 5; do one "$s" "$f"; done; done  # retry failures, one at a time
python tools/merge_folds.py "$OUT"/*.npz --json "$OUT/summary.json" > "$OUT/report.txt" 2>&1
echo "done $NAME" >> "$OUT/report.txt"
