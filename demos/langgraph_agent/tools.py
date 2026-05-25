"""Demo tools: math and mock search."""

from __future__ import annotations


def math_eval(expression: str) -> tuple[bool, str]:
    """Safely evaluate simple arithmetic (digits and +-*/ only)."""
    allowed = set("0123456789+-*/(). ")
    if not expression or not all(char in allowed for char in expression):
        return False, "invalid expression"
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
    except Exception as exc:
        return False, str(exc)
    return True, str(result)


def search_mock(query: str) -> tuple[bool, str]:
    """Return deterministic mock search hits."""
    if not query.strip():
        return False, "empty query"
    return True, f"mock results for: {query}"
