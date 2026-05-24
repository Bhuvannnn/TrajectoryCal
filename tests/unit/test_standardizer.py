"""GAC robust standardizer tests."""

from __future__ import annotations

import numpy as np
import pytest

from trajectorycal.gac.standardizer import GACRobustStandardizer, missing_indicator_name


def test_fit_transform_shape_and_missing_indicators() -> None:
    X = np.array(
        [
            [1.0, 2.0, 3.0],
            [np.nan, 4.0, 5.0],
            [7.0, 8.0, 9.0],
        ],
        dtype=np.float64,
    )
    names = ["tc_feat_a", "tc_feat_b", "tc_feat_c"]
    scaler = GACRobustStandardizer()
    out = scaler.fit_transform(X, feature_names=names)
    assert out.shape == (3, 6)
    assert scaler.output_feature_names_ == names + [missing_indicator_name(n) for n in names]
    assert out[1, 3] == pytest.approx(1.0)  # tc_feat_a missing on row 1
    assert out[0, 3] == pytest.approx(0.0)


def test_transform_invariance_on_same_input() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    names = [f"tc_feat_{i}" for i in range(4)]
    scaler = GACRobustStandardizer().fit(X, feature_names=names)
    first = scaler.transform(X)
    second = scaler.transform(X)
    np.testing.assert_allclose(first, second)


def test_transform_requires_fit() -> None:
    scaler = GACRobustStandardizer()
    with pytest.raises(RuntimeError):
        scaler.transform(np.array([[1.0]]))
