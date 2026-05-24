"""GAC robust feature standardization (median/IQR).

Transfer protocol (General Agent Calibrator, Zhang et al. 2026):
  1. Fit median, IQR, and clip percentiles on a **multi-domain training pool** only.
  2. At OOD inference, apply the same statistics — **no refit** on the target domain.
  3. Missing values are imputed with the training median; ``tc_feat_<name>_missing`` = 1.

See docs/ARCHITECTURE.md §7.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

_DEFAULT_IQR_EPS = 1e-8


def missing_indicator_name(feature_name: str) -> str:
    """Name of the missing-indicator column for a base feature."""
    return f"{feature_name}_missing"


@dataclass
class GACRobustStandardizer:
    """Robust scaler with percentile clipping and missing-value indicators."""

    clip_lower_percentile: float = 1.0
    clip_upper_percentile: float = 99.0
    feature_names_: list[str] = field(default_factory=list)
    output_feature_names_: list[str] = field(default_factory=list)
    median_: npt.NDArray[np.floating] | None = None
    iqr_: npt.NDArray[np.floating] | None = None
    low_: npt.NDArray[np.floating] | None = None
    high_: npt.NDArray[np.floating] | None = None

    def fit(
        self,
        X: npt.NDArray[np.floating],
        *,
        feature_names: list[str] | None = None,
    ) -> GACRobustStandardizer:
        """Fit per-feature median, IQR, clip bounds, and imputation medians."""
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2:
            msg = "X must be a 2D array"
            raise ValueError(msg)
        n_features = array.shape[1]
        self.feature_names_ = list(feature_names or [f"tc_feat_{i}" for i in range(n_features)])
        if len(self.feature_names_) != n_features:
            msg = "feature_names length must match X.shape[1]"
            raise ValueError(msg)

        self.median_ = np.nanmedian(array, axis=0)
        q25 = np.nanpercentile(array, 25.0, axis=0)
        q75 = np.nanpercentile(array, 75.0, axis=0)
        self.iqr_ = q75 - q25
        self.iqr_ = np.where(self.iqr_ < _DEFAULT_IQR_EPS, 1.0, self.iqr_)
        self.low_ = np.nanpercentile(array, self.clip_lower_percentile, axis=0)
        self.high_ = np.nanpercentile(array, self.clip_upper_percentile, axis=0)

        self.output_feature_names_ = list(self.feature_names_) + [
            missing_indicator_name(name) for name in self.feature_names_
        ]
        return self

    def transform(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Clip, impute NaNs, standardize, and append missing indicators."""
        if self.median_ is None or self.iqr_ is None or self.low_ is None or self.high_ is None:
            msg = "standardizer must be fit before transform"
            raise RuntimeError(msg)

        array = np.asarray(X, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != len(self.feature_names_):
            msg = f"expected {len(self.feature_names_)} features, got {array.shape[1]}"
            raise ValueError(msg)

        missing = np.isnan(array)
        filled = np.where(missing, self.median_, array)
        clipped = np.clip(filled, self.low_, self.high_)
        standardized = (clipped - self.median_) / self.iqr_

        indicators = missing.astype(np.float64)
        return np.hstack([standardized, indicators]).astype(np.float64)

    def fit_transform(
        self,
        X: npt.NDArray[np.floating],
        *,
        feature_names: list[str] | None = None,
    ) -> npt.NDArray[np.floating]:
        """Fit and transform in one step."""
        return self.fit(X, feature_names=feature_names).transform(X)
