"""Stitch per-fold outputs of `train.py --k-fold 5 --fold i --fold-out ...` and report.

    .venv/bin/python tools/merge_folds.py OUT_DIR/seed42-fold*.npz [--json summary.json]
        [--scores merged-scores.npz]

Reports, for the shipped model (`full`) and two offline ablations computed from the saved
member probabilities (`no_arbiter`: ensemble without the digit arbiter; `no_sp`: also without
the specialist), the pooled out-of-fold weighted-F1, the error count, class-0 F1 and the
fitting-track (training) error, then the error rate under every stress shift and on the
official GTSRB test images (evaluation only). Several seeds: pass all their files; rows are
grouped by seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import specialist_blend


def variant_predictions(members):
    """members: (5, rows, 5) in SPECS order -> {variant: predictions} for offline variants."""
    base = members[:4].mean(axis=0)
    return {"no_arbiter": specialist_blend(base, members[4], 0.3).argmax(axis=1),
            "no_sp": base.argmax(axis=1)}


def scores(labels, predictions):
    return {"wf1": float(f1_score(labels, predictions, average="weighted")),
            "errors": int((labels != predictions).sum()),
            "error_rate": float((labels != predictions).mean()),
            "f1_0": float(f1_score(labels, predictions, labels=[0], average="macro",
                                   zero_division=0)),
            "rows": len(labels)}


def merge_seed(files):
    """Pooled results of one seed's folds."""
    data = [np.load(f, allow_pickle=False) for f in files]
    folds = sorted(int(d["fold"]) for d in data)
    k = int(data[0]["k"])
    if folds != list(range(1, k + 1)):
        raise ValueError(f"Expected folds 1..{k}, got {folds}")
    labels = data[0]["labels"]
    keys = sorted({key.rsplit("/", 1)[0] for d in data for key in d.files
                   if key.startswith(("stress/", "external/")) and key.endswith("/pred")})
    result = defaultdict(dict)
    # In-distribution OOF.
    pred = np.empty(len(labels), np.int64)
    members = np.zeros((5, len(labels), 5), np.float32)
    train_wrong = train_rows = 0
    for d in data:
        pred[d["valid"]] = d["pred"]
        members[:, d["valid"]] = d["member_probs"]
        train_wrong += int((d["train_pred"] != labels[d["train"]]).sum())
        train_rows += len(d["train"])
    result["oof"]["full"] = scores(labels, pred)
    for name, p in variant_predictions(members).items():
        result["oof"][name] = scores(labels, p)
    result["oof"]["full"]["train_error_rate"] = train_wrong / train_rows
    # Stress shifts: validation rows of every fold, pooled. External: every fold model scores
    # the same images, so the error is averaged over folds.
    for key in keys:
        kind = key.split("/")[0]
        if kind == "stress":
            y = np.concatenate([d["stress/labels"] for d in data])
            full = np.concatenate([d[f"{key}/pred"] for d in data])
            mem = np.concatenate([d[f"{key}/members"] for d in data], axis=1)
            result[key]["full"] = scores(y, full)
            for name, p in variant_predictions(mem).items():
                result[key][name] = scores(y, p)
        else:
            y = data[0]["external/labels"]
            per_fold = [scores(y, d[f"{key}/pred"]) for d in data]
            result[key]["full"] = {m: float(np.mean([s[m] for s in per_fold]))
                                   for m in per_fold[0]}
            for name in ("no_arbiter", "no_sp"):
                vs = [scores(y, variant_predictions(d[f"{key}/members"])[name]) for d in data]
                result[key][name] = {m: float(np.mean([s[m] for s in vs])) for m in vs[0]}
    return dict(result), data


def merged_scores(data, path):
    """One npz in train.py --save-scores layout, for tools/calib_report.py."""
    out = {key[len("scores/"):]: data_[key] for data_ in data for key in data_.files
           if key.startswith("scores/")}
    fold = np.zeros(len(data[0]["labels"]), np.int64)
    for d in data:
        fold[d["valid"]] = int(d["fold"])
    np.savez_compressed(path, labels=data[0]["labels"], groups=data[0]["groups"], fold=fold,
                        seed=int(data[0]["seed"]), members=data[0]["members"], **out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--scores", type=Path, default=None,
                        help="Write merged SVM scores (only with one seed)")
    args = parser.parse_args(argv)
    by_seed = defaultdict(list)
    for f in args.files:
        with np.load(f) as d:
            by_seed[int(d["seed"])].append(f)
    summary = {}
    for seed, files in sorted(by_seed.items()):
        summary[seed], data = merge_seed(sorted(files))
        if args.scores and len(by_seed) == 1:
            merged_scores(data, args.scores)
    rows = sorted({key for s in summary.values() for key in s})
    rows = ["oof"] + [r for r in rows if r.startswith("stress/")] + \
        [r for r in rows if r.startswith("external/")]
    seeds = sorted(summary)
    for variant in ("full", "no_arbiter", "no_sp"):
        print(f"\n== {variant}  (error % per seed {seeds}, mean; class-0 F1 mean)")
        for row in rows:
            cells = [summary[s].get(row, {}).get(variant) for s in seeds]
            if any(c is None for c in cells):
                continue
            errs = [100 * c["error_rate"] for c in cells]
            extra = ""
            if row == "oof":
                extra = (f"  wF1 {np.mean([c['wf1'] for c in cells]):.4f}  errors "
                         f"{[c['errors'] for c in cells]}")
                if variant == "full":
                    extra += ("  train err % " + " ".join(
                        f"{100 * c['train_error_rate']:.3f}" for c in cells))
            print(f"{row:<22} " + " ".join(f"{e:6.2f}" for e in errs)
                  + f"  | {np.mean(errs):6.2f}  f1_0 {np.mean([c['f1_0'] for c in cells]):.3f}"
                  + extra)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
