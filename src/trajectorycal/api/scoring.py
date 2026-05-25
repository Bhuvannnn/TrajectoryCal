"""Online scoring pipeline: features → GAC → calibrator → policy."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

from trajectorycal.features.extractor import FeatureExtractor
from trajectorycal.gac.bundle import GACBundle
from trajectorycal.policy.engine import PolicyEngine
from trajectorycal.schema.events import CalibrationResult, Contribution, Trajectory

logger = logging.getLogger(__name__)


class ScoringService:
    """Score trajectories with a loaded GAC bundle and policy engine."""

    def __init__(
        self,
        bundle: GACBundle,
        extractor: FeatureExtractor,
        policy_engine: PolicyEngine,
    ) -> None:
        self._bundle = bundle
        self._extractor = extractor
        self._policy_engine = policy_engine

    def score(
        self,
        trajectory: Trajectory,
        *,
        upto_step: int | None = None,
    ) -> CalibrationResult:
        """Extract features, calibrate, and decide policy action."""
        feature_vector = self._extractor.extract(trajectory, upto_step=upto_step)
        x_raw = _features_to_row(feature_vector.features, self._bundle.standardizer.feature_names_)
        x_std = self._bundle.standardizer.transform(x_raw)
        probs = self._bundle.calibrator.predict_proba(x_std)
        p_success = float(probs[0])
        top_contributions = _top_contributions(
            self._bundle,
            x_std[0],
            top_k=5,
        )
        decision = self._policy_engine.decide(p_success, trajectory=trajectory)

        logger.info(
            "scored_trajectory",
            extra={
                "trace_id": trajectory.trace_id,
                "p_success": p_success,
                "action": decision.action.value,
            },
        )

        return CalibrationResult(
            trace_id=trajectory.trace_id,
            p_success=p_success,
            top_contributions=top_contributions,
            policy_action=decision.action.value,
            policy_reason=decision.reason,
        )


def _features_to_row(
    features: dict[str, float],
    feature_names: list[str],
) -> npt.NDArray[np.floating]:
    row = [float(features[name]) if name in features else np.nan for name in feature_names]
    return np.asarray([row], dtype=np.float64)


def _top_contributions(
    bundle: GACBundle,
    x_std_row: npt.NDArray[np.floating],
    *,
    top_k: int,
) -> list[Contribution]:
    calibrator = bundle.calibrator
    coef = calibrator._model.coef_[0]
    names = calibrator.feature_names
    if len(names) != len(x_std_row):
        return []

    weighted = [(name, float(coef[i] * x_std_row[i])) for i, name in enumerate(names)]
    weighted.sort(key=lambda item: abs(item[1]), reverse=True)
    return [Contribution(feature=name, value=value) for name, value in weighted[:top_k]]
