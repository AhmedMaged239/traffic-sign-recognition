"""Digit evidence for the shipped model: a digit SVM on block D plus font-template matching
(block N), combined by a small calibrator into P(20 | the sign is a 20 or a 30).

Training happens inside train.py's fit/calibration split, so every input the calibrator sees
on the calibration tracks comes from models fitted on the fit tracks only:

1. The digit SVM is fitted on fit-track rows (+ their 20/30 copies, + any outside digit data).
2. The calibrator ("share model") is fitted on calibration rows that are truly 20 or 30.
   In "arbiter" mode it also gets the main ensemble's 20-vs-30 log-odds on those rows.
3. The digit SVM is refitted on all training tracks; the share model is kept (as for refit).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from digit_model.model import DigitModel
from inference import svm_decision_function

MODES = ("split", "arbiter")


def log_odds(probabilities):
    """log P(20) / P(30) of 5-class probabilities, as one column."""
    p0 = np.clip(probabilities[:, 0], 1e-6, None)
    p1 = np.clip(probabilities[:, 1], 1e-6, None)
    return np.log(p0 / p1)[:, None]


class DigitEvidence:
    """Digit SVM + font templates -> 6 raw inputs, and the share model on top of them."""

    blocks = ("D", "N")

    def __init__(self, templates, mode, components=128):
        if mode not in MODES:
            raise ValueError(f"Unknown digit mode {mode}")
        self.templates, self.mode, self.components = templates, mode, components

    def register(self):
        """Make blocks D and N available to the shared feature extraction (features.py)."""
        import digit_model

        digit_model.register(self.templates)

    def fit_svm(self, X, y):
        """(Re)fit the digit SVM pipeline on block-D rows X with digit labels y."""
        self.estimator = DigitModel("svc", self.components)._fit_estimator(X, y)
        return self

    def inputs(self, blocks):
        """[digit SVM scores for 2 / 3 / other, NCC with 2, NCC with 3, NCC difference]."""
        return np.hstack(
            [
                svm_decision_function(self.estimator, blocks["D"]),
                np.asarray(blocks["N"], dtype=np.float64),
            ]
        )

    def features(self, blocks, probabilities):
        """The share model's inputs; arbiter mode prepends the ensemble's log-odds."""
        inputs = self.inputs(blocks)
        if self.mode == "arbiter":
            inputs = np.hstack([log_odds(probabilities), inputs])
        return inputs

    def fit_share(self, blocks, probabilities, labels):
        """Fit P(20 | 20 or 30) on calibration rows that are truly 20 or 30. `probabilities`
        are the main ensemble's (used only in arbiter mode)."""
        if not np.isin(labels, (0, 1)).all() or len(np.unique(labels)) != 2:
            raise ValueError(
                "The share model needs calibration rows of both 20 and 30 only"
            )
        self.share_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                max_iter=2000,
                class_weight="balanced" if self.mode == "split" else None,
            ),
        )
        self.share_model.fit(self.features(blocks, probabilities), labels)
        return self

    def share(self, blocks, probabilities):
        """P(20 | 20 or 30) for every row."""
        return self.share_model.predict_proba(self.features(blocks, probabilities))[
            :, 0
        ]
