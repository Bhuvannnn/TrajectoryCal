"""FastAPI dependency injection.

See docs/ARCHITECTURE.md §8.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request

from trajectorycal.api.scoring import ScoringService
from trajectorycal.config.settings import Settings
from trajectorycal.features.extractor import FeatureExtractor
from trajectorycal.gac.bundle import GACBundle, load_gac_bundle
from trajectorycal.policy.engine import PolicyEngine
from trajectorycal.policy.thresholds import load_policy_thresholds
from trajectorycal.policy.verifiers import RuleBasedVerifier
from trajectorycal.store.factory import create_store
from trajectorycal.store.protocol import TrajectoryStore


@dataclass
class AppServices:
    """Shared runtime services for the API."""

    settings: Settings
    store: TrajectoryStore
    bundle: GACBundle
    extractor: FeatureExtractor
    policy_engine: PolicyEngine
    scoring_service: ScoringService


@lru_cache
def get_settings() -> Settings:
    """Cached application settings."""
    return Settings()


def build_services(settings: Settings | None = None) -> AppServices:
    """Construct all runtime services (used by app factory and tests)."""
    resolved = settings or Settings()
    store = create_store(resolved)
    bundle = load_gac_bundle(resolved.model_path)
    extractor = FeatureExtractor()
    policy_engine = PolicyEngine(
        load_policy_thresholds(resolved),
        verifier=RuleBasedVerifier(),
    )
    scoring_service = ScoringService(bundle, extractor, policy_engine)
    return AppServices(
        settings=resolved,
        store=store,
        bundle=bundle,
        extractor=extractor,
        policy_engine=policy_engine,
        scoring_service=scoring_service,
    )


def get_services(request: Request) -> AppServices:
    """Return services attached to the FastAPI app."""
    services: AppServices | None = getattr(request.app.state, "services", None)
    if services is None:
        msg = "application services not initialized"
        raise RuntimeError(msg)
    return services


def get_store(services: Annotated[AppServices, Depends(get_services)]) -> TrajectoryStore:
    return services.store


def get_scoring_service(
    services: Annotated[AppServices, Depends(get_services)],
) -> ScoringService:
    return services.scoring_service
