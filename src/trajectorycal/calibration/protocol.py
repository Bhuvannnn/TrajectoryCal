"""Calibrator port protocol.

See docs/DESIGN_PATTERNS.md §1.3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt


class CalibratorProtocol(Protocol):
    """Fit on feature matrix X, predict success probability."""

    def fit(self, X: npt.NDArray[np.floating], y: npt.NDArray[np.integer]) -> None:
        """Fit on training features and binary labels."""
        ...

    def predict_proba(self, X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Return P(success) for each row in X."""
        ...

    def save(self, path: Path) -> None:
        """Persist model artifact."""
        ...

    @classmethod
    def load(cls, path: Path) -> CalibratorProtocol:
        """Load model artifact."""
        ...
