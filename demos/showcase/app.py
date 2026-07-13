"""Interview showcase API: preset agent runs + live scoring UI."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from trajectorycal.api.deps import build_services
from trajectorycal.schema.events import CalibrationResult, Trajectory

_SHOWCASE_ROOT = Path(__file__).resolve().parent
_STATIC = _SHOWCASE_ROOT / "static"
_RUNS_FILE = _SHOWCASE_ROOT / "fixtures" / "runs.json"


class RunSummary(BaseModel):
    id: str
    title: str
    subtitle: str
    task: str
    event_count: int
    label_success: bool | None = None


class RunDetail(BaseModel):
    id: str
    title: str
    subtitle: str
    task: str
    trajectory: Trajectory


class ScoreResponse(BaseModel):
    calibration: CalibrationResult
    features: dict[str, float]
    last_step_confidence: float | None = None
    label_success: bool | None = None


@lru_cache
def _load_runs() -> dict[str, dict[str, Any]]:
    if not _RUNS_FILE.exists():
        msg = f"Missing {_RUNS_FILE}; run: python demos/showcase/build_runs.py"
        raise FileNotFoundError(msg)
    data = json.loads(_RUNS_FILE.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data["runs"]}


def _last_llm_confidence(trajectory: Trajectory) -> float | None:
    confidences: list[float] = []
    for event in trajectory.events:
        if event.event_type != "llm_call":
            continue
        raw = event.payload.get("confidence")
        if isinstance(raw, (int, float)):
            confidences.append(float(raw))
    return confidences[-1] if confidences else None


def create_showcase_app() -> FastAPI:
    app = FastAPI(
        title="TrajectoryCal Showcase",
        description="One-click interview demo for trajectory scoring",
        version="0.1.0",
    )
    app.state.services = build_services()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/api/runs", response_model=list[RunSummary])
    def list_runs() -> list[RunSummary]:
        runs = _load_runs()
        summaries: list[RunSummary] = []
        for run_id, item in runs.items():
            trajectory = Trajectory.model_validate(item["trajectory"])
            summaries.append(
                RunSummary(
                    id=run_id,
                    title=str(item["title"]),
                    subtitle=str(item["subtitle"]),
                    task=str(item["task"]),
                    event_count=len(trajectory.events),
                    label_success=trajectory.label_success,
                )
            )
        return summaries

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    def get_run(run_id: str) -> RunDetail:
        item = _load_runs().get(run_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
        trajectory = Trajectory.model_validate(item["trajectory"])
        return RunDetail(
            id=run_id,
            title=str(item["title"]),
            subtitle=str(item["subtitle"]),
            task=str(item["task"]),
            trajectory=trajectory,
        )

    @app.post("/api/runs/{run_id}/score", response_model=ScoreResponse)
    def score_run(run_id: str) -> ScoreResponse:
        item = _load_runs().get(run_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
        trajectory = Trajectory.model_validate(item["trajectory"])
        services = app.state.services
        calibration = services.scoring_service.score(trajectory)
        feature_vector = services.extractor.extract(trajectory)
        return ScoreResponse(
            calibration=calibration,
            features=feature_vector.features,
            last_step_confidence=_last_llm_confidence(trajectory),
            label_success=trajectory.label_success,
        )

    app.mount("/static", StaticFiles(directory=_STATIC), name="static")
    return app


app = create_showcase_app()
