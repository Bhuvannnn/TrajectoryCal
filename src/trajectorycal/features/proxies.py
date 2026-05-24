"""Confidence and logprob proxies when framework omits logprobs.

See docs/TECH_STACK.md §5 and docs/DESIGN_PATTERNS.md §4.
"""

from __future__ import annotations

import math
from typing import Protocol

from trajectorycal.schema.events import TrajectoryEvent


class ConfidenceProxyProtocol(Protocol):
    def score(self, event: TrajectoryEvent) -> float | None:
        """Return a [0, 1] confidence proxy for an LLM step, or None if not applicable."""
        ...


class ConfidenceProxy:
    """Map llm_call payloads to a scalar confidence in [0, 1].

    Priority: ``mean_logprob`` → ``confidence`` → mean of ``logprobs`` list → 0.5 default.
    """

    default_score: float = 0.5

    def score(self, event: TrajectoryEvent) -> float | None:
        if event.event_type != "llm_call":
            return None
        payload = event.payload
        if "mean_logprob" in payload:
            raw = float(payload["mean_logprob"])
            return _clip01(math.exp(raw))
        if "confidence" in payload:
            return _clip01(float(payload["confidence"]))
        logprobs = payload.get("logprobs")
        if isinstance(logprobs, list) and logprobs:
            values = [float(x) for x in logprobs]
            return _clip01(math.exp(sum(values) / len(values)))
        return self.default_score

    def logprob_volatility(self, event: TrajectoryEvent) -> float | None:
        """Intra-step volatility from payload or spread of token logprobs."""
        if event.event_type != "llm_call":
            return None
        payload = event.payload
        if "logprob_volatility" in payload:
            return max(0.0, float(payload["logprob_volatility"]))
        logprobs = payload.get("logprobs")
        if isinstance(logprobs, list) and len(logprobs) >= 2:
            values = [float(x) for x in logprobs]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            return math.sqrt(variance)
        return None


def confidence_series(
    events: list[TrajectoryEvent],
    proxy: ConfidenceProxy | None = None,
) -> list[tuple[int, float]]:
    """Ordered (step_index, confidence) pairs for llm_call events."""
    impl = proxy or ConfidenceProxy()
    series: list[tuple[int, float]] = []
    for event in events:
        if event.event_type != "llm_call":
            continue
        score = impl.score(event)
        if score is not None:
            series.append((event.step_index, score))
    return series


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))
