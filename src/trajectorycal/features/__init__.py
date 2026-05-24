"""HTC-inspired feature extraction."""

from __future__ import annotations

from trajectorycal.features.extractor import FeatureExtractor, slice_events
from trajectorycal.features.registry import FeatureRegistry, FeatureSpec, load_feature_registry
from trajectorycal.features.synthetic import (
    FAILURE_MODES,
    generate_trajectory,
    label_for_mode,
    write_synthetic_dataset,
)

__all__ = [
    "FAILURE_MODES",
    "FeatureExtractor",
    "FeatureRegistry",
    "FeatureSpec",
    "generate_trajectory",
    "label_for_mode",
    "load_feature_registry",
    "slice_events",
    "write_synthetic_dataset",
]
