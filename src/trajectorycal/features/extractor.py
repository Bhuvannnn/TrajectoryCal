"""HTC-inspired feature extractor.

See docs/ARCHITECTURE.md §6 and docs/DESIGN_PATTERNS.md §11.
"""

from __future__ import annotations

from trajectorycal.features.proxies import ConfidenceProxy
from trajectorycal.features.registry import FeatureRegistry, load_feature_registry
from trajectorycal.schema.events import FeatureVector, Trajectory, TrajectoryEvent


class FeatureExtractor:
    """Compute registered trajectory features (optionally up to an online step)."""

    def __init__(
        self,
        registry: FeatureRegistry | None = None,
        *,
        proxy: ConfidenceProxy | None = None,
    ) -> None:
        self._registry = registry or load_feature_registry()
        self._proxy = proxy or ConfidenceProxy()

    @property
    def registry(self) -> FeatureRegistry:
        return self._registry

    def extract(
        self,
        trajectory: Trajectory,
        *,
        upto_step: int | None = None,
    ) -> FeatureVector:
        """Extract features using events with step_index <= upto_step (inclusive)."""
        events = slice_events(trajectory.events, upto_step)
        features = self._registry.compute_all(events, proxy=self._proxy)
        return FeatureVector(
            trace_id=trajectory.trace_id,
            features=features,
            version=self._registry.version,
        )


def slice_events(
    events: list[TrajectoryEvent],
    upto_step: int | None,
) -> list[TrajectoryEvent]:
    """Return prefix of events for online scoring (no future leakage)."""
    if upto_step is None:
        return list(events)
    return [event for event in events if event.step_index <= upto_step]
