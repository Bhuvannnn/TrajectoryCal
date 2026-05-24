"""Application settings loaded from environment.

See .env.example and docs/TECH_STACK.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """TrajectoryCal configuration (TRAJECTORYCAL_* env vars)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TRAJECTORYCAL_",
        extra="ignore",
    )

    llm_mode: Literal["mock", "groq", "google"] = "mock"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"
    store_backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: Path = Field(default=Path("./data/trajectorycal.db"))
    database_url: str | None = None
    model_path: Path = Field(default=Path("./artifacts/gac_calibrator.joblib"))
    escalate_threshold: float = 0.35
    stop_threshold: float = 0.15
