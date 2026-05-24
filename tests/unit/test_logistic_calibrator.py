"""Logistic calibrator fit/predict/save/load tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trajectorycal.calibration.logistic import LogisticCalibrator
from trajectorycal.calibration.train import train_calibrator


@pytest.fixture
def toy_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    split = 60
    names = [f"tc_feat_{i}" for i in range(4)]
    return X[:split], y[:split], X[split:], y[split:], names


def test_fit_predict_roundtrip(toy_data: tuple) -> None:
    X_train, y_train, X_val, y_val, names = toy_data
    model = train_calibrator(
        X_train, y_train, X_val, y_val, feature_names=names, use_isotonic=False,
    )
    probs = model.predict_proba(X_val)
    assert probs.shape == (len(y_val),)
    assert np.all((probs >= 0) & (probs <= 1))


def test_save_load_roundtrip(toy_data: tuple, tmp_path: Path) -> None:
    X_train, y_train, X_val, y_val, names = toy_data
    model = train_calibrator(X_train, y_train, X_val, y_val, feature_names=names)
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = LogisticCalibrator.load(path)
    np.testing.assert_allclose(model.predict_proba(X_val), loaded.predict_proba(X_val))
