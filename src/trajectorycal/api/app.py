"""FastAPI application and HTTP routes.

See docs/ARCHITECTURE.md §8.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from trajectorycal.api.deps import AppServices, build_services, get_scoring_service, get_store
from trajectorycal.api.scoring import ScoringService
from trajectorycal.api.telemetry import configure_opentelemetry
from trajectorycal.config.settings import Settings
from trajectorycal.errors import SchemaValidationError, StoreError, TrajectoryCalError
from trajectorycal.schema.builder import TrajectoryBuilder
from trajectorycal.schema.events import CalibrationResult, Trajectory, TrajectoryEvent
from trajectorycal.store.protocol import TrajectoryStore

logger = logging.getLogger(__name__)

INGEST_COUNTER = Counter(
    "trajectorycal_events_ingested_total",
    "Total trajectory events ingested",
    ["event_type"],
)
SCORE_COUNTER = Counter(
    "trajectorycal_scores_total",
    "Total trajectory scores computed",
    ["policy_action"],
)
SCORE_LATENCY = Histogram(
    "trajectorycal_score_latency_seconds",
    "Latency of score endpoint",
)


class BatchIngestRequest(BaseModel):
    """Batch event ingest body."""

    events: list[TrajectoryEvent] = Field(min_length=1)


class ScoreRequest(BaseModel):
    """Optional online scoring parameters."""

    upto_step: int | None = Field(default=None, ge=0)


def create_app(settings: Settings | None = None, *, services: AppServices | None = None) -> FastAPI:
    """Create FastAPI app with injected services (for tests and production)."""
    configure_opentelemetry()
    app_services = services or build_services(settings)
    app = FastAPI(
        title="TrajectoryCal",
        version="0.1.0",
        description="Trajectory-level confidence calibration for AI agents",
    )
    app.state.services = app_services

    @app.exception_handler(SchemaValidationError)
    async def _schema_validation_handler(
        _request: Any,
        exc: SchemaValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error_code": "schema_validation_error", "detail": str(exc)},
        )

    @app.exception_handler(StoreError)
    async def _store_error_handler(_request: Any, exc: StoreError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"error_code": "store_error", "detail": str(exc)},
        )

    @app.exception_handler(TrajectoryCalError)
    async def _domain_error_handler(_request: Any, exc: TrajectoryCalError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error_code": "trajectorycal_error", "detail": str(exc)},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/events", status_code=status.HTTP_201_CREATED)
    def ingest_event(
        event: TrajectoryEvent,
        store: Annotated[TrajectoryStore, Depends(get_store)],
    ) -> dict[str, str]:
        store.append_event(event)
        INGEST_COUNTER.labels(event_type=event.event_type).inc()
        return {"trace_id": event.trace_id, "step_index": str(event.step_index)}

    @app.post("/v1/events/batch", status_code=status.HTTP_201_CREATED)
    def ingest_batch(
        body: BatchIngestRequest,
        store: Annotated[TrajectoryStore, Depends(get_store)],
    ) -> dict[str, str | int]:
        trace_ids = {event.trace_id for event in body.events}
        if len(trace_ids) != 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "error_code": "batch_trace_mismatch",
                    "detail": "batch must contain events for a single trace_id",
                },
            )
        trace_id = next(iter(trace_ids))
        builder = TrajectoryBuilder(trace_id)
        for event in sorted(body.events, key=lambda item: item.step_index):
            builder.append(event)
        builder.finalize()

        for event in sorted(body.events, key=lambda item: item.step_index):
            store.append_event(event)
            INGEST_COUNTER.labels(event_type=event.event_type).inc()

        return {"trace_id": trace_id, "ingested": len(body.events)}

    @app.post("/v1/score/{trace_id}", response_model=CalibrationResult)
    def score_trajectory(
        trace_id: str,
        store: Annotated[TrajectoryStore, Depends(get_store)],
        scoring: Annotated[ScoringService, Depends(get_scoring_service)],
        body: ScoreRequest | None = None,
    ) -> CalibrationResult:
        trajectory = store.get_trajectory(trace_id)
        if trajectory is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "trajectory_not_found",
                    "detail": f"unknown trace_id: {trace_id}",
                },
            )
        if not trajectory.events:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "error_code": "empty_trajectory",
                    "detail": f"trajectory {trace_id} has no events",
                },
            )

        upto_step = body.upto_step if body is not None else None
        with SCORE_LATENCY.time():
            result = scoring.score(trajectory, upto_step=upto_step)
        SCORE_COUNTER.labels(policy_action=result.policy_action).inc()
        return result

    @app.get("/v1/trajectories/{trace_id}", response_model=Trajectory)
    def get_trajectory(
        trace_id: str,
        store: Annotated[TrajectoryStore, Depends(get_store)],
    ) -> Trajectory:
        trajectory = store.get_trajectory(trace_id)
        if trajectory is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "trajectory_not_found",
                    "detail": f"unknown trace_id: {trace_id}",
                },
            )
        return trajectory

    return app


def __getattr__(name: str) -> FastAPI:
    """Lazy ``app`` for uvicorn without eager bundle load on import."""
    if name == "app":
        return create_app()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
