"""Store factory."""

from __future__ import annotations

from trajectorycal.config.settings import Settings
from trajectorycal.errors import StoreError
from trajectorycal.store.protocol import TrajectoryStore
from trajectorycal.store.sqlite import SQLiteTrajectoryStore


def create_store(settings: Settings) -> TrajectoryStore:
    """Create a TrajectoryStore from application settings."""
    if settings.store_backend == "sqlite":
        return SQLiteTrajectoryStore(settings.sqlite_path)
    msg = f"unsupported store backend: {settings.store_backend!r}"
    raise StoreError(msg)
