# TrajectoryCal — Design Patterns & Code Quality

Production-level conventions for a **readable, modular, testable** codebase suitable for portfolio review.

---

## 1. Architectural patterns

### 1.1 Hexagonal architecture (ports & adapters)

- **Domain core** (`features`, `calibration`, `gac`, `policy`) has **zero** imports from FastAPI, LangGraph, SQLAlchemy.
- **Ports:** `Protocol` classes in `trajectorycal/ports.py` (or per-module `protocols.py`).
- **Adapters:** `adapters/langgraph.py`, `store/sqlite.py`, `api/routes.py`.

```python
# ports.py
class TrajectoryStore(Protocol):
    def append_event(self, event: TrajectoryEvent) -> None: ...
    def get_trajectory(self, trace_id: str) -> Trajectory | None: ...
```

### 1.2 Pipeline / staged processing

Offline and online paths share stages:

`Trajectory → FeatureVector → StandardizedVector → Score → PolicyDecision`

Each stage is a **pure function** or small class with `.transform()` — composable in tests.

### 1.3 Strategy pattern

- `CalibratorProtocol`: `LogisticCalibrator`, `LightGBMCalibrator` (optional)
- `ConfidenceProxyProtocol`: logprob-based vs self-consistency vs heuristic
- `PolicyActionHandler`: pluggable verifiers and escalation sinks

### 1.4 Registry pattern

- Feature definitions in `configs/features_v1.yaml` + `FeatureRegistry` class
- Enables GAC versioning without code forks

### 1.5 Builder pattern

- `TrajectoryBuilder` accumulates streaming events, validates ordering, emits `Trajectory` on `finalize()`

### 1.6 Factory pattern

- `create_store(settings) -> TrajectoryStore`
- `create_calibrator(settings) -> CalibratorProtocol`

---

## 2. SOLID mapping

| Principle | Application |
|-----------|-------------|
| **S** | One module per concern: `features/extractor.py` does not train models |
| **O** | New features via registry, not editing extractor monolith |
| **L** | All `TrajectoryStore` implementations honor Protocol |
| **I** | Small protocols (`Scorer`, `Store`, `Adapter`) not god interfaces |
| **D** | `PolicyEngine` depends on `Scorer` protocol, not concrete sklearn |

---

## 3. Python conventions

### 3.1 Style

- **PEP 8** via `ruff` (line length 100)
- **Type hints** on all public functions; `mypy --strict` on `src/trajectorycal`
- **`from __future__ import annotations`** in every module
- **Dataclasses / Pydantic** for structured data — no loose dicts across module boundaries

### 3.2 Naming

| Entity | Convention | Example |
|--------|------------|---------|
| Feature keys | `tc_feat_<snake_case>` | `tc_feat_tool_error_rate` |
| Config env vars | `TRAJECTORYCAL_*` | `TRAJECTORYCAL_MODEL_PATH` |
| Test files | `test_<module>.py` | `test_extractor.py` |
| Private helpers | `_leading_underscore` | `_compute_slope` |

### 3.3 Error handling

- Domain errors: subclass `TrajectoryCalError` (e.g. `IncompleteTrajectoryError`)
- API layer maps to HTTP 4xx/5xx with stable `error_code` string
- **Never** bare `except:` — log context with `trace_id`
- Adapters: swallow framework errors only after emitting `system` event with error payload

### 3.4 Logging

```python
import logging
logger = logging.getLogger(__name__)

logger.info("scored_trajectory", extra={"trace_id": trace_id, "p_success": p, "action": action})
```

Structured `extra=` fields for Grafana Loki-style queries later.

### 3.5 Configuration

- Single `Settings` class (`pydantic-settings`) loaded once
- No `os.getenv` scattered in business logic

---

## 4. Feature engineering rules

1. **Deterministic:** same trajectory → same features (fixed random seeds only in clustering reports).
2. **Documented:** each feature has docstring with formula reference in `features/definitions.py`.
3. **Missing data:** explicit imputation + `*_missing` indicator features.
4. **No label leakage:** features use only events up to current step for online scoring.
5. **Bounded:** clip extreme values before standardization (winsorize at 1st/99th percentile from train).

---

## 5. ML / calibration practices

- **Train/val/test** split by `trace_id`, not by event
- **OOD split** by `domain` field for GAC evaluation
- Save **full artifact bundle**: model + scaler stats + feature registry version + sklearn version
- Report **baselines** alongside HTC every time
- **No fabricated metrics** in README — only from `evaluate.py` output

---

## 6. API design

- REST version prefix `/v1/`
- Request/response bodies are Pydantic models (auto OpenAPI)
- Idempotent ingest: same `(trace_id, step_index, event_type)` can upsert or reject with 409 — pick one and document
- Pagination on list endpoints: `limit` + `cursor`

---

## 7. Testing patterns

| Pattern | Use |
|---------|-----|
| **Golden files** | `tests/fixtures/trajectories/*.json` → expected features |
| **Parametrize** | Multiple failure modes in one test module |
| **Factory** | `tests/factories.py` builds synthetic trajectories |
| **TestClient** | FastAPI integration without running server |
| **Property tests** (optional) | `hypothesis` for feature bounds |

Coverage gate: **80%** on `trajectorycal` package excluding `demos/`.

---

## 8. Documentation patterns

- Module-level docstring: purpose + link to `docs/ARCHITECTURE.md` section
- Public classes: Google-style docstrings
- Complex formulas: comment + link to paper appendix
- ADRs for major forks: `docs/adr/001-sqlite-default.md`

---

## 9. Git & PR hygiene

- Conventional commits: `feat:`, `fix:`, `docs:`, `test:`
- One phase per PR (maps to PROMPTS.md) when possible
- PR description: what, why, test plan checkbox

---

## 10. Anti-patterns (do not)

- God class `TrajectoryCal` doing ingest + train + API + plots
- Importing LangGraph inside `features/`
- Storing raw LLM prompts in DB without redaction option
- Hard-coded thresholds in business logic (use config)
- Silent `pass` on scoring failures
- Copy-pasting paper feature code without tests

---

## 11. Example: feature extractor skeleton

```python
class FeatureExtractor:
    """HTC-inspired process features. See docs/ARCHITECTURE.md §6."""

    def __init__(self, registry: FeatureRegistry) -> None:
        self._registry = registry

    def extract(self, trajectory: Trajectory, *, upto_step: int | None = None) -> FeatureVector:
        events = self._slice_events(trajectory, upto_step)
        raw: dict[str, float] = {}
        for spec in self._registry.enabled():
            raw[spec.name] = spec.compute(events)
        return FeatureVector(trace_id=trajectory.trace_id, features=raw, version=self._registry.version)
```

---

## 12. Resume-quality checklist

Before marking project "done":

- [ ] `ruff check` clean
- [ ] `mypy` clean on core
- [ ] README architecture diagram matches code
- [ ] Model card with **real** ECE numbers
- [ ] One-command demo script documented
- [ ] No secrets in git history
