"""Load trajectories and build feature matrices for training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from trajectorycal.features.extractor import FeatureExtractor
from trajectorycal.schema.events import Trajectory


@dataclass(frozen=True)
class LabeledFeatureMatrix:
    """Feature matrix with labels and trace ids for splitting."""

    X: npt.NDArray[np.floating]
    y: npt.NDArray[np.integer]
    trace_ids: list[str]
    feature_names: list[str]
    trajectories: list[Trajectory]


def load_trajectories_from_dir(data_dir: Path) -> list[Trajectory]:
    """Load all trajectory JSON files from a directory."""
    paths = sorted(data_dir.glob("*.json"))
    trajectories: list[Trajectory] = []
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        trajectories.append(Trajectory.model_validate(raw))
    return trajectories


def build_labeled_matrix(
    trajectories: list[Trajectory],
    *,
    extractor: FeatureExtractor | None = None,
) -> LabeledFeatureMatrix:
    """Extract features and labels; rows with missing label_success are skipped."""
    impl = extractor or FeatureExtractor()
    rows: list[list[float]] = []
    labels: list[int] = []
    trace_ids: list[str] = []
    kept_trajectories: list[Trajectory] = []
    feature_names: list[str] | None = None

    for trajectory in trajectories:
        if trajectory.label_success is None:
            continue
        vector = impl.extract(trajectory)
        if feature_names is None:
            feature_names = sorted(vector.features.keys())
        row = [vector.features[name] for name in feature_names]
        rows.append(row)
        labels.append(1 if trajectory.label_success else 0)
        trace_ids.append(trajectory.trace_id)
        kept_trajectories.append(trajectory)

    if not rows:
        msg = "no labeled trajectories found"
        raise ValueError(msg)

    return LabeledFeatureMatrix(
        X=np.asarray(rows, dtype=np.float64),
        y=np.asarray(labels, dtype=np.int64),
        trace_ids=trace_ids,
        feature_names=feature_names or [],
        trajectories=kept_trajectories,
    )


def train_val_split_by_trace_id(
    data: LabeledFeatureMatrix,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[LabeledFeatureMatrix, LabeledFeatureMatrix]:
    """Split by trace_id (not by row) for honest evaluation."""
    rng = np.random.default_rng(seed)
    unique_ids = sorted(set(data.trace_ids))
    rng.shuffle(unique_ids)
    val_count = max(1, int(len(unique_ids) * val_fraction))
    val_ids = set(unique_ids[:val_count])
    train_ids = set(unique_ids) - val_ids

    def _subset(id_set: set[str]) -> LabeledFeatureMatrix:
        indices = [i for i, tid in enumerate(data.trace_ids) if tid in id_set]
        return LabeledFeatureMatrix(
            X=data.X[indices],
            y=data.y[indices],
            trace_ids=[data.trace_ids[i] for i in indices],
            feature_names=data.feature_names,
            trajectories=[data.trajectories[i] for i in indices],
        )

    return _subset(train_ids), _subset(val_ids)


def filter_trajectories_by_domain(
    trajectories: list[Trajectory],
    domains: set[str],
) -> list[Trajectory]:
    """Keep trajectories whose ``domain`` field is in ``domains``."""
    return [t for t in trajectories if t.domain in domains]


def load_trajectories_from_domain_dirs(
    base_dir: Path,
    domain_names: list[str],
) -> list[Trajectory]:
    """Load trajectories from ``base_dir/<domain>/*.json``."""
    all_trajectories: list[Trajectory] = []
    for name in domain_names:
        domain_dir = base_dir / name
        if domain_dir.is_dir():
            all_trajectories.extend(load_trajectories_from_dir(domain_dir))
    return all_trajectories
