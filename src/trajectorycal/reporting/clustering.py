"""K-means clustering on standardized features for failure-mode analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class ClusterSummary:
    """K-means cluster statistics."""

    n_clusters: int
    cluster_sizes: dict[int, int]
    failure_rate_by_cluster: dict[int, float]
    labels: list[int]


def cluster_failure_modes(
    X: npt.NDArray[np.floating],
    y: npt.NDArray[np.integer],
    *,
    n_clusters: int = 5,
    random_state: int = 42,
) -> ClusterSummary:
    """Cluster standardized feature rows and summarize failure rates."""
    if X.shape[0] < n_clusters:
        msg = f"need at least {n_clusters} samples for k-means, got {X.shape[0]}"
        raise ValueError(msg)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)

    cluster_sizes: dict[int, int] = {}
    failure_rate_by_cluster: dict[int, float] = {}
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        cluster_sizes[cluster_id] = int(mask.sum())
        if cluster_sizes[cluster_id] == 0:
            failure_rate_by_cluster[cluster_id] = 0.0
        else:
            failure_rate_by_cluster[cluster_id] = float(1.0 - y[mask].mean())

    return ClusterSummary(
        n_clusters=n_clusters,
        cluster_sizes=cluster_sizes,
        failure_rate_by_cluster=failure_rate_by_cluster,
        labels=[int(label) for label in labels],
    )
