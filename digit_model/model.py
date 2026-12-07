"""The 20 / 30 / other digit classifier."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TWO, THREE, OTHER = 0, 1, 2


def digit_labels(sign_labels):
    """Main class ids (0 = 20 km/h, 1 = 30 km/h, 2-4 = not a 20/30 sign) -> digit labels."""
    return np.minimum(np.asarray(sign_labels), OTHER)


class DigitModel:
    """Scale -> PCA -> RBF SVM (or a dense MLP), then a calibrator fitted on held-out tracks."""

    def __init__(self, kind="svc", components=128):
        self.kind, self.components = kind, components

    def fit(self, X, y, calibration_X, calibration_y, refit_X=None, refit_y=None):
        """Fit on (X, y) and calibrate on the held-out calibration rows. If refit rows are
        given (the fitting and calibration tracks together), the classifier is then fitted
        again on them and the calibrator is kept."""
        self.estimator = self._fit_estimator(X, y)
        self._pre_refit = (
            self.estimator
        )  # kept for score dumps (train.py --save-scores)
        self.calibrator = LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced"
        )
        self.calibrator.fit(self._scores(calibration_X), calibration_y)
        if not np.array_equal(self.calibrator.classes_, np.arange(3)):
            raise ValueError("Digit calibration data must contain 2, 3 and other")
        if refit_X is not None:
            self.estimator = self._fit_estimator(refit_X, refit_y)
        return self

    def _fit_estimator(self, X, y):
        components = min(self.components, len(X) - 1, X.shape[1])
        if self.kind == "svc":
            classifier = SVC(
                C=10,
                kernel="rbf",
                gamma="scale",
                decision_function_shape="ovr",
                random_state=42,
                cache_size=256,
            )
        elif self.kind == "mlp":  # dense layers only; no convolutions
            classifier = MLPClassifier(
                (256, 64),
                alpha=1e-3,
                early_stopping=True,
                max_iter=200,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown digit model kind: {self.kind}")
        estimator = Pipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(components, svd_solver="randomized", random_state=0)),
                ("clf", classifier),
            ]
        )
        return estimator.fit(X, y)

    def _scores(self, X):
        """Calibrator inputs: SVM decision values, or MLP log-probabilities."""
        if self.kind == "svc":
            return self.estimator.decision_function(X)
        return np.log(np.clip(self.estimator.predict_proba(X), 1e-6, 1.0))

    def raw_scores(self, X):
        """Uncalibrated scores of the current (refitted, if refit) classifier."""
        return self._scores(X)

    def pre_refit_scores(self, X):
        """Uncalibrated scores of the classifier fitted before any refit."""
        estimator, self.estimator = self.estimator, self._pre_refit
        try:
            return self._scores(X)
        finally:
            self.estimator = estimator

    def predict_proba(self, X):
        """Columns: P("2"), P("3"), P(other)."""
        return self.calibrator.predict_proba(self._scores(X))
