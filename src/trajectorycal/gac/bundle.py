"""GAC artifact bundle: standardizer + calibrator + registry version.

Single joblib file enables OOD transfer: standardize with frozen train stats, then predict.
See docs/ARCHITECTURE.md §7 and Agentic Confidence Calibration (GAC).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import numpy.typing as npt

from trajectorycal.calibration.logistic import LogisticCalibrator
from trajectorycal.calibration.protocol import CalibratorProtocol
from trajectorycal.gac.standardizer import GACRobustStandardizer


@dataclass
class GACBundle:
    """Persisted GAC model: robust standardizer + calibrated classifier."""

    standardizer: GACRobustStandardizer
    calibrator: LogisticCalibrator
    feature_registry_version: str
    train_domains: list[str]

    def transform(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Apply frozen GAC standardization (no refit)."""
        return self.standardizer.transform(X)

    def predict_proba(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Standardize raw features and return P(success)."""
        X_std = self.transform(X)
        return self.calibrator.predict_proba(X_std)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> GACBundle:
        bundle = joblib.load(path)
        if not isinstance(bundle, GACBundle):
            msg = f"expected GACBundle at {path}, got {type(bundle)!r}"
            raise TypeError(msg)
        return bundle


def load_gac_bundle(path: Path) -> GACBundle:
    """Load GAC bundle from disk."""
    return GACBundle.load(path)


def is_gac_bundle(path: Path) -> bool:
    """Return True if path exists and contains a GACBundle."""
    if not path.exists():
        return False
    try:
        obj = joblib.load(path)
    except Exception:
        return False
    return isinstance(obj, GACBundle)


def load_scorer(path: Path) -> CalibratorProtocol | GACBundle:
    """Load GACBundle or legacy LogisticCalibrator artifact."""
    if is_gac_bundle(path):
        return GACBundle.load(path)
    return LogisticCalibrator.load(path)


class GACScorer:
    """Wrapper that standardizes raw feature rows before calibration."""

    def __init__(self, bundle: GACBundle) -> None:
        self._bundle = bundle

    def predict_proba(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        return self._bundle.predict_proba(X)

    @classmethod
    def load(cls, path: Path) -> GACScorer:
        return cls(GACBundle.load(path))
