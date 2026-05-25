"""Feature importance from trained GAC bundle."""

from __future__ import annotations

from trajectorycal.gac.bundle import GACBundle


def _base_feature_name(name: str) -> str:
    if name.endswith("_missing"):
        return name[: -len("_missing")]
    return name


def top_feature_importance(
    bundle: GACBundle,
    *,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Aggregate coefficients by base feature name (merge missing indicators)."""
    coef = bundle.calibrator._model.coef_[0]
    names = bundle.calibrator.feature_names
    aggregated: dict[str, float] = {}

    for name, weight in zip(names, coef, strict=True):
        base = _base_feature_name(name)
        current = aggregated.get(base)
        if current is None or abs(weight) > abs(current):
            aggregated[base] = float(weight)

    ranked = sorted(aggregated.items(), key=lambda item: abs(item[1]), reverse=True)
    return ranked[:top_k]
