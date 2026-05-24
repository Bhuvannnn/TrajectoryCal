"""Train GAC bundle (standardizer + calibrator)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from trajectorycal.calibration.train import train_calibrator
from trajectorycal.features.registry import load_feature_registry
from trajectorycal.gac.bundle import GACBundle
from trajectorycal.gac.standardizer import GACRobustStandardizer


def train_gac_bundle(
    X_train: npt.NDArray[np.floating],
    y_train: npt.NDArray[np.integer],
    X_val: npt.NDArray[np.floating],
    y_val: npt.NDArray[np.integer],
    *,
    feature_names: list[str],
    train_domains: list[str],
    use_isotonic: bool = True,
    random_state: int = 42,
) -> GACBundle:
    """Fit standardizer on train domains, then L1 logistic on standardized features."""
    standardizer = GACRobustStandardizer()
    standardizer.fit(X_train, feature_names=feature_names)
    X_train_std = standardizer.transform(X_train)
    X_val_std = standardizer.transform(X_val)

    calibrator = train_calibrator(
        X_train_std,
        y_train,
        X_val_std,
        y_val,
        feature_names=standardizer.output_feature_names_,
        use_isotonic=use_isotonic,
        random_state=random_state,
    )
    registry = load_feature_registry()
    return GACBundle(
        standardizer=standardizer,
        calibrator=calibrator,
        feature_registry_version=registry.version,
        train_domains=list(train_domains),
    )
