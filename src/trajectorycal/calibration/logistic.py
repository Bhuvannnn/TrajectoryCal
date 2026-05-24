"""L1-regularized logistic regression calibrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import joblib
import numpy as np
import numpy.typing as npt
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from trajectorycal.calibration.protocol import CalibratorProtocol


@dataclass
class CalibratorBundle:
    """Serialized calibrator artifact."""

    model: LogisticRegression
    feature_names: list[str]
    isotonic: IsotonicRegression | None = None
    sklearn_version: str | None = None


class LogisticCalibrator:
    """L1 logistic regression with optional isotonic calibration on validation scores."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        self._model = LogisticRegression(
            solver="liblinear",
            l1_ratio=1.0,
            C=C,
            max_iter=max_iter,
            random_state=random_state,
        )
        self._isotonic: IsotonicRegression | None = None
        self._feature_names: list[str] = []

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def fit(
        self,
        X: npt.NDArray[np.floating],
        y: npt.NDArray[np.integer],
        *,
        feature_names: list[str] | None = None,
    ) -> None:
        self._feature_names = list(feature_names or [f"f{i}" for i in range(X.shape[1])])
        self._model.fit(X, y)

    def fit_isotonic(
        self,
        val_scores: npt.NDArray[np.floating],
        y_val: npt.NDArray[np.integer],
    ) -> None:
        """Post-hoc isotonic calibration on validation predicted scores."""
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(val_scores, y_val)
        self._isotonic = iso

    def predict_proba(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        raw = cast(npt.NDArray[np.floating], self._model.predict_proba(X)[:, 1])
        if self._isotonic is None:
            return raw
        return cast(npt.NDArray[np.floating], self._isotonic.predict(raw))

    def save(self, path: Path) -> None:
        import sklearn

        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = CalibratorBundle(
            model=self._model,
            feature_names=self._feature_names,
            isotonic=self._isotonic,
            sklearn_version=sklearn.__version__,
        )
        joblib.dump(bundle, path)

    @classmethod
    def load(cls, path: Path) -> LogisticCalibrator:
        bundle: CalibratorBundle = joblib.load(path)
        calibrator = cls()
        calibrator._model = bundle.model
        calibrator._feature_names = list(bundle.feature_names)
        calibrator._isotonic = bundle.isotonic
        return calibrator


def load_calibrator(path: Path) -> CalibratorProtocol:
    """Load calibrator from joblib path."""
    return LogisticCalibrator.load(path)
