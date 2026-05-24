"""HTC-inspired v1 feature definitions (pure functions).

See docs/ARCHITECTURE.md §6. Each function maps sliced events → scalar feature value.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from trajectorycal.features.proxies import ConfidenceProxy, confidence_series
from trajectorycal.schema.events import TrajectoryEvent

FeatureFn = Callable[[list[TrajectoryEvent]], float]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def feat_step_count(events: list[TrajectoryEvent]) -> float:
    """Number of events in the sliced trajectory (inclusive window)."""
    return float(len(events))


def feat_tool_error_rate(events: list[TrajectoryEvent]) -> float:
    """Failed tool_result count / total tool_result count (0 if none)."""
    results = [e for e in events if e.event_type == "tool_result"]
    if not results:
        return 0.0
    failures = sum(1 for e in results if not bool(e.payload.get("success", False)))
    return failures / len(results)


def feat_retry_count(events: list[TrajectoryEvent]) -> float:
    """Tool calls that follow a failed result for the same tool_name."""
    last_success: dict[str, bool | None] = {}
    retries = 0
    for event in events:
        if event.event_type == "tool_result":
            tool = str(event.payload["tool_name"])
            last_success[tool] = bool(event.payload.get("success", False))
        elif event.event_type == "tool_call":
            tool = str(event.payload["tool_name"])
            if last_success.get(tool) is False:
                retries += 1
    return float(retries)


def feat_conf_mean(events: list[TrajectoryEvent], proxy: ConfidenceProxy | None = None) -> float:
    """Mean per-LLM confidence (proxy when logprobs absent)."""
    scores = [score for _, score in confidence_series(events, proxy)]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def feat_conf_std(events: list[TrajectoryEvent], proxy: ConfidenceProxy | None = None) -> float:
    """Population std of per-LLM confidence scores."""
    scores = [score for _, score in confidence_series(events, proxy)]
    if len(scores) < 2:
        return 0.0
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return math.sqrt(variance)


def feat_conf_slope(events: list[TrajectoryEvent], proxy: ConfidenceProxy | None = None) -> float:
    """OLS slope of confidence vs step_index across llm_call events."""
    series = confidence_series(events, proxy)
    if len(series) < 2:
        return 0.0
    xs = [float(step) for step, _ in series]
    ys = [score for _, score in series]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    den = sum((x - x_mean) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return num / den


def feat_plan_churn(events: list[TrajectoryEvent]) -> float:
    """max(0, unique plan_text count − 1) from plan_update events."""
    plans = {str(e.payload.get("plan_text", "")) for e in events if e.event_type == "plan_update"}
    plans.discard("")
    return float(max(0, len(plans) - 1))


def feat_early_error_ratio(events: list[TrajectoryEvent]) -> float:
    """Share of tool failures occurring in the first half of event steps."""
    failures = [
        e
        for e in events
        if e.event_type == "tool_result" and not bool(e.payload.get("success", False))
    ]
    if not failures:
        return 0.0
    if not events:
        return 0.0
    max_step = max(e.step_index for e in events)
    midpoint = max_step / 2.0
    early = sum(1 for e in failures if e.step_index <= midpoint)
    return early / len(failures)


def feat_logprob_volatility_mean(
    events: list[TrajectoryEvent],
    proxy: ConfidenceProxy | None = None,
) -> float:
    """Mean intra-step logprob volatility; proxy uses |Δconfidence| between LLM steps."""
    impl = proxy or ConfidenceProxy()
    vols: list[float] = []
    for event in events:
        if event.event_type != "llm_call":
            continue
        v = impl.logprob_volatility(event)
        if v is not None:
            vols.append(v)
    if vols:
        return sum(vols) / len(vols)
    series = [score for _, score in confidence_series(events, impl)]
    if len(series) < 2:
        return 0.0
    deltas = [abs(series[i] - series[i - 1]) for i in range(1, len(series))]
    return sum(deltas) / len(deltas)


def feat_retrieval_unique_docs(events: list[TrajectoryEvent]) -> float:
    """Count of distinct doc_ids across retrieval events."""
    docs: set[str] = set()
    for event in events:
        if event.event_type != "retrieval":
            continue
        raw = event.payload.get("doc_ids", [])
        if isinstance(raw, list):
            docs.update(str(doc_id) for doc_id in raw)
    return float(len(docs))


def feat_retrieval_overlap(events: list[TrajectoryEvent]) -> float:
    """Mean Jaccard overlap between consecutive retrieval doc_id sets."""
    sets: list[set[str]] = []
    for event in events:
        if event.event_type != "retrieval":
            continue
        raw = event.payload.get("doc_ids", [])
        if isinstance(raw, list):
            sets.append({str(doc_id) for doc_id in raw})
    if len(sets) < 2:
        return 0.0
    overlaps: list[float] = []
    for left, right in zip(sets, sets[1:], strict=False):
        union = left | right
        if not union:
            overlaps.append(0.0)
        else:
            overlaps.append(len(left & right) / len(union))
    return sum(overlaps) / len(overlaps)


def feat_contradiction_score(events: list[TrajectoryEvent]) -> float:
    """Heuristic v1: mean(1 − Jaccard_word) between consecutive assistant texts on llm_call."""
    texts: list[str] = []
    for event in events:
        if event.event_type != "llm_call":
            continue
        text = event.payload.get("assistant_text") or event.payload.get("content")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip().lower())
    if len(texts) < 2:
        return 0.0
    scores: list[float] = []
    for first, second in zip(texts, texts[1:], strict=False):
        scores.append(_text_mismatch(first, second))
    return sum(scores) / len(scores)


def _text_mismatch(left: str, right: str) -> float:
    left_tokens = set(_TOKEN_RE.findall(left))
    right_tokens = set(_TOKEN_RE.findall(right))
    if not left_tokens and not right_tokens:
        return 0.0
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    jaccard = len(left_tokens & right_tokens) / len(union)
    return 1.0 - jaccard


# Registry name → compute function (confidence features bind proxy at call site).
FEATURE_COMPUTE_FNS: dict[str, FeatureFn] = {
    "tc_feat_step_count": feat_step_count,
    "tc_feat_tool_error_rate": feat_tool_error_rate,
    "tc_feat_retry_count": feat_retry_count,
    "tc_feat_plan_churn": feat_plan_churn,
    "tc_feat_early_error_ratio": feat_early_error_ratio,
    "tc_feat_retrieval_unique_docs": feat_retrieval_unique_docs,
    "tc_feat_retrieval_overlap": feat_retrieval_overlap,
    "tc_feat_contradiction_score": feat_contradiction_score,
}

CONFIDENCE_FEATURE_NAMES = frozenset(
    {
        "tc_feat_conf_mean",
        "tc_feat_conf_std",
        "tc_feat_conf_slope",
        "tc_feat_logprob_volatility_mean",
    }
)
