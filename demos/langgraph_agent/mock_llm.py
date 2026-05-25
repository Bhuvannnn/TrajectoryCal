"""Deterministic mock LLM for demo and CI (no API keys)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MockLLMResponse:
    """Structured mock completion."""

    content: str
    confidence: float


class MockLLM:
    """Rule-based responses keyed by node name."""

    def invoke(self, *, node: str, task: str, context: str = "") -> MockLLMResponse:
        if node == "plan":
            return MockLLMResponse(
                content=f"Plan for task: use tools then answer. Task={task}",
                confidence=0.78,
            )
        if node == "answer":
            return MockLLMResponse(
                content=f"Final answer based on: {context}",
                confidence=0.72 if "error" not in context.lower() else 0.41,
            )
        return MockLLMResponse(content=f"Mock response for {node}", confidence=0.65)
