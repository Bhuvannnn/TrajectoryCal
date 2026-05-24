"""Simple baselines for calibration comparison.

See docs/PRD.md §4.6.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from trajectorycal.features.proxies import ConfidenceProxy
from trajectorycal.schema.events import Trajectory


class LastStepBaseline:
    """Final LLM confidence (or proxy) as P(success)."""

    def __init__(self, proxy: ConfidenceProxy | None = None) -> None:
        self._proxy = proxy or ConfidenceProxy()

    def predict_proba_trajectories(
        self,
        trajectories: list[Trajectory],
    ) -> npt.NDArray[np.floating]:
        scores: list[float] = []
        for trajectory in trajectories:
            last_conf = 0.5
            for event in reversed(trajectory.events):
                if event.event_type == "llm_call":
                    score = self._proxy.score(event)
                    last_conf = score if score is not None else 0.5
                    break
            scores.append(last_conf)
        return np.asarray(scores, dtype=np.float64)


class StepCountHeuristic:
    """More steps → lower success probability: p = 1 / (1 + step_count / scale)."""

    def __init__(self, scale: float = 10.0) -> None:
        self._scale = scale

    def predict_proba_trajectories(
        self,
        trajectories: list[Trajectory],
    ) -> npt.NDArray[np.floating]:
        scores: list[float] = []
        for trajectory in trajectories:
            count = len(trajectory.events)
            prob = 1.0 / (1.0 + count / self._scale)
            scores.append(prob)
        return np.asarray(scores, dtype=np.float64)


def predict_proba_from_step_count(step_count: float, *, scale: float = 10.0) -> float:
    """Scalar helper for step-count heuristic."""
    return 1.0 / (1.0 + step_count / scale)
