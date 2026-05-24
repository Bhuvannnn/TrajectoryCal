"""Synthetic labeled trajectory generation for training and tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from trajectorycal.schema.events import Trajectory, TrajectoryEvent

FailureMode = Literal[
    "success",
    "tool_failure",
    "low_confidence",
    "high_contradiction",
    "plan_churn",
]

FAILURE_MODES: tuple[FailureMode, ...] = (
    "success",
    "tool_failure",
    "low_confidence",
    "high_contradiction",
    "plan_churn",
)

_MODE_TO_LABEL: dict[FailureMode, bool] = {
    "success": True,
    "tool_failure": False,
    "low_confidence": False,
    "high_contradiction": False,
    "plan_churn": False,
}


def label_for_mode(mode: FailureMode) -> bool:
    """Return run-level success label for a failure mode."""
    return _MODE_TO_LABEL[mode]


def generate_trajectory(
    trace_id: str,
    mode: FailureMode,
    *,
    seed: int = 0,
    domain: str = "synthetic",
) -> Trajectory:
    """Build a deterministic labeled trajectory for the given failure mode."""
    base = datetime(2026, 5, 24, 12, 0, 0, tzinfo=UTC)
    run_id = f"run-{seed:04d}"
    events: list[TrajectoryEvent] = []

    def add(
        step: int,
        event_type: str,
        payload: dict[str, object],
        metadata: dict[str, object] | None = None,
    ) -> None:
        events.append(
            TrajectoryEvent(
                trace_id=trace_id,
                run_id=run_id,
                step_index=step,
                timestamp=base + timedelta(seconds=step),
                event_type=event_type,  # type: ignore[arg-type]
                framework="synthetic",
                payload=payload,
                metadata=metadata or {},
            )
        )

    add(0, "system", {"message": f"start {mode}"})
    add(1, "plan_update", {"plan_text": "step-a"})
    add(2, "llm_call", {"model_id": "mock", "confidence": 0.85, "assistant_text": "answer alpha"})
    add(3, "retrieval", {"doc_ids": ["doc-1", "doc-2"]})

    if mode == "plan_churn":
        add(4, "plan_update", {"plan_text": "step-b-revised"})
        add(5, "plan_update", {"plan_text": "step-c-revised"})
    else:
        add(4, "tool_call", {"tool_name": "search"})
        tool_ok = mode != "tool_failure"
        add(5, "tool_result", {"tool_name": "search", "success": tool_ok})

    conf_second = 0.35 if mode == "low_confidence" else 0.75
    text_second = (
        "completely different omega zulu"
        if mode == "high_contradiction"
        else "answer alpha continued"
    )
    add(
        6,
        "llm_call",
        {
            "model_id": "mock",
            "confidence": conf_second,
            "assistant_text": text_second,
            "logprob_volatility": 0.2 if mode == "low_confidence" else 0.05,
        },
    )

    if mode == "tool_failure":
        add(7, "tool_call", {"tool_name": "search"})
        add(8, "tool_result", {"tool_name": "search", "success": False})
    elif mode == "plan_churn":
        add(7, "retrieval", {"doc_ids": ["doc-3"]})
        add(8, "retrieval", {"doc_ids": ["doc-4", "doc-5"]})
    else:
        add(7, "tool_call", {"tool_name": "summarize"})
        add(8, "tool_result", {"tool_name": "summarize", "success": True})

    add(9, "human", {"content": "done"})

    return Trajectory(
        trace_id=trace_id,
        events=events,
        label_success=label_for_mode(mode),
        domain=domain,
    )


GAC_TRAIN_DOMAINS: tuple[str, ...] = ("synthetic_a", "synthetic_b")
GAC_OOD_DOMAIN: str = "synthetic_c"


def write_synthetic_dataset(
    output_dir: Path,
    count: int = 100,
    *,
    seed_offset: int = 0,
    domain: str = "synthetic",
) -> list[Path]:
    """Write ``count`` trajectory JSON files; return paths written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        mode = FAILURE_MODES[index % len(FAILURE_MODES)]
        trace_id = f"{domain}-{seed_offset + index:04d}"
        trajectory = generate_trajectory(
            trace_id,
            mode,
            seed=seed_offset + index,
            domain=domain,
        )
        path = output_dir / f"{trace_id}.json"
        path.write_text(
            json.dumps(trajectory.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def write_gac_domain_datasets(
    base_dir: Path,
    *,
    per_domain: int = 50,
) -> dict[str, list[Path]]:
    """Write synthetic_a, synthetic_b (train) and synthetic_c (OOD) subdirectories."""
    offsets = {"synthetic_a": 0, "synthetic_b": 10_000, "synthetic_c": 20_000}
    written: dict[str, list[Path]] = {}
    for domain, offset in offsets.items():
        out = base_dir / domain
        written[domain] = write_synthetic_dataset(
            out,
            count=per_domain,
            seed_offset=offset,
            domain=domain,
        )
    return written
