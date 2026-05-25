"""Event collectors for API ingest and in-process testing."""

from __future__ import annotations

import httpx
from starlette.testclient import TestClient

from trajectorycal.schema.events import TrajectoryEvent


class InMemoryEventCollector:
    """Collect events in a list (tests and local debugging)."""

    def __init__(self) -> None:
        self.events: list[TrajectoryEvent] = []

    def send(self, event: TrajectoryEvent) -> None:
        self.events.append(event)


class HttpApiEventCollector:
    """POST events to TrajectoryCal REST API."""

    def __init__(
        self,
        client: httpx.Client | TestClient,
        *,
        base_url: str = "http://127.0.0.1:8000",
    ) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    def send(self, event: TrajectoryEvent) -> None:
        payload = event.model_dump(mode="json")
        if isinstance(self._client, TestClient):
            response = self._client.post("/v1/events", json=payload)
        else:
            response = self._client.post(f"{self._base_url}/v1/events", json=payload)
        response.raise_for_status()
