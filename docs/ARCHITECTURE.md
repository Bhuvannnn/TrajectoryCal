# TrajectoryCal — Architecture

**Version:** 0.1  
**Style:** Modular monolith (Python package) + optional services via Docker Compose

---

## 1. System context

```mermaid
flowchart TB
    subgraph agents [Agent Runtimes]
        LG[LangGraph Demo Agent]
        Other[Future: CrewAI / AutoGen adapter]
    end

    subgraph ingest [Ingestion Layer]
        Adapter[Framework Adapters]
        Bus[Event Collector / Buffer]
        OTel[OpenTelemetry optional]
    end

    subgraph core [TrajectoryCal Core]
        Schema[Trajectory Event Schema]
        Store[(Trajectory Store)]
        FE[Feature Extractor HTC]
        GAC[GAC Standardizer]
        Cal[Calibrator Model]
        Pol[Policy Engine]
    end

    subgraph serve [Serving & Ops]
        API[FastAPI Service]
        Rep[Model Card Reporter]
        Mon[Evidently / Prometheus metrics]
    end

    LG --> Adapter
    Other --> Adapter
    Adapter --> Bus
    Bus --> Schema
    Schema --> Store
    Store --> FE
    FE --> GAC
    GAC --> Cal
    Cal --> Pol
    Pol --> API
    Store --> Rep
    Cal --> Rep
    API --> Mon
```

---

## 2. Repository layout (target)

```
TrajectoryCal/
├── src/trajectorycal/
│   ├── __init__.py
│   ├── schema/           # Pydantic models: TrajectoryEvent, Trajectory
│   ├── adapters/         # langgraph.py, otel.py, synthetic.py
│   ├── store/            # sqlite.py, postgres.py (Protocol)
│   ├── features/         # extractor.py, registry.py, htc/*.py
│   ├── calibration/      # train.py, predict.py, baselines.py
│   ├── gac/              # standardizer.py, registry versioning
│   ├── policy/           # engine.py, actions.py
│   ├── api/              # FastAPI app, routes
│   ├── reporting/        # model_card.py, plots.py
│   └── config/           # settings.py (pydantic-settings)
├── demos/
│   └── langgraph_agent/  # Runnable demo + scripts
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── configs/
│   ├── features_v1.yaml
│   └── policy_default.yaml
├── docker/
│   └── compose.yml
├── docs/                 # You are here
├── scripts/
│   ├── train_calibrator.py
│   ├── evaluate.py
│   └── generate_synthetic.py
├── artifacts/            # gitignored trained models
├── data/                 # gitignored datasets
└── reports/              # generated model cards
```

---

## 3. Core domain model

### 3.1 `TrajectoryEvent`

Atomic unit of observability. Immutable after append.

```python
# Conceptual — implement with Pydantic v2
class TrajectoryEvent(BaseModel):
    trace_id: str
    run_id: str
    step_index: int
    timestamp: datetime
    event_type: Literal["llm_call", "tool_call", "tool_result", "plan_update", "retrieval", "human", "system"]
    framework: str = "unknown"
    payload: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### 3.2 `Trajectory`

Ordered events + run-level label (for training only).

```python
class Trajectory(BaseModel):
    trace_id: str
    events: list[TrajectoryEvent]
    label_success: bool | None = None  # None at online inference
    domain: str = "default"            # for GAC eval splits
```

### 3.3 `FeatureVector`

```python
class FeatureVector(BaseModel):
    trace_id: str
    features: dict[str, float]   # keys: tc_feat_<name>
    version: str = "v1"
```

### 3.4 `CalibrationResult`

```python
class CalibrationResult(BaseModel):
    trace_id: str
    p_success: float
    top_contributions: list[tuple[str, float]]  # feature, weight * value
    policy_action: str
    policy_reason: str
```

---

## 4. Module responsibilities

| Module | Responsibility | Depends on |
|--------|----------------|------------|
| `schema` | Validation, JSON Schema export | pydantic |
| `adapters` | Translate framework callbacks → events | schema only |
| `store` | Append/query trajectories | schema |
| `features` | HTC feature computation | schema |
| `gac` | Robust scaling + feature registry | features |
| `calibration` | Fit/predict sklearn models | gac, features |
| `policy` | Threshold → action | calibration |
| `api` | HTTP: ingest, score, health | all above |
| `reporting` | ECE, plots, clusters | calibration, store |

**Dependency rule:** `schema` → `features` → `calibration` → `policy`. `adapters` and `api` are outer layers.

---

## 5. Data flows

### 5.1 Offline training

```
trajectories (labeled)
    → FeatureExtractor.extract_batch()
    → GACStandardizer.fit() on train domains
    → LogisticRegression.fit(X, y)
    → optional IsotonicCalibration on val
    → save artifacts/gac_calibrator.joblib
    → evaluate.py → reports/model_card.md
```

### 5.2 Online scoring

```
streaming events
    → TrajectoryBuilder (per trace_id)
    → on step N or on complete:
        → features → standardize → predict → policy
    → emit CalibrationResult + OTel span (optional)
```

---

## 6. HTC feature groups (implementation map)

Align with paper terminology; implement pragmatic subsets first.

| Paper group | TrajectoryCal features (v1) |
|-------------|----------------------------|
| Cross-step dynamics | `tc_feat_conf_mean`, `_std`, `_slope`, `tc_feat_step_count` |
| Intra-step stability | `tc_feat_logprob_volatility_mean` (or proxy) |
| Tool/environment | `tc_feat_tool_error_rate`, `tc_feat_retry_count` |
| Plan / structure | `tc_feat_plan_churn`, `tc_feat_early_error_ratio` |
| Retrieval | `tc_feat_retrieval_unique_docs`, `tc_feat_retrieval_overlap` |
| Contradiction | `tc_feat_contradiction_score` (heuristic v1) |

Feature names are **stable** for GAC transfer. Version bump (`features_v2.yaml`) when adding features.

---

## 7. GAC standardization

```
x_raw = extractor(trajectory)
x_std = (x_raw - median_train) / IQR_train   # per feature, clip outliers
p = sigmoid(w @ x_std + b)
```

- Fit `median_train`, `IQR_train` on **multi-domain** training pool only.
- At OOD inference: apply same stats — **no refit**.
- Missing features (framework didn't emit logprobs): impute with train median; set `tc_feat_<name>_missing=1`.

---

## 8. API surface (FastAPI)

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/v1/events` | Ingest single event |
| POST | `/v1/events/batch` | Batch ingest |
| POST | `/v1/score/{trace_id}` | Score current trajectory |
| GET | `/v1/trajectories/{trace_id}` | Debug fetch |
| GET | `/health` | Liveness |
| GET | `/metrics` | Prometheus (optional) |

Auth v1: optional `X-API-Key` from env (stub for portfolio).

---

## 9. Storage

**Default (zero ops):** SQLite file `data/trajectorycal.db`

**Optional compose profile `postgres`:** Postgres 16 for “production-like” story

**Not required for v1:** ClickHouse — add `compose.clickhouse.yml` profile only if you ingest >100k events locally

Events stored as JSON column or normalized tables:

- `runs(trace_id, domain, label_success, created_at)`
- `events(id, trace_id, step_index, event_type, payload_json, ...)`

---

## 10. Observability

| Signal | Mechanism |
|--------|-----------|
| Traces | OpenTelemetry → OTLP → Jaeger (compose optional) |
| Metrics | `prometheus_client` counters: ingest, score latency, policy actions |
| Dashboards | Grafana JSON dashboards (import in compose) |
| ML drift | Evidently report on feature distributions (offline script) |

---

## 11. Security & privacy

- No PII in synthetic demo; redact `payload` fields in adapters via allowlist
- `.env` never committed; `.cursorignore` excludes `data/`, `artifacts/`
- API binds `127.0.0.1` in dev docs unless explicitly exposed

---

## 12. Deployment topology

**Dev:** `uvicorn trajectorycal.api.app:app --reload`

**Demo stack:** `docker compose -f docker/compose.yml up`

```text
┌─────────────┐     ┌──────────────┐     ┌─────────┐
│ Demo Agent  │────▶│ TrajectoryCal│────▶│ SQLite  │
│ (LangGraph) │     │   FastAPI    │     └─────────┘
└─────────────┘     └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │ Grafana      │ (optional)
                    │ Prometheus   │
                    └──────────────┘
```

K8s: documented as future; not in MVP compose.

---

## 13. Extension points

| Extension | Interface |
|-----------|-----------|
| New framework | `BaseAdapter.emit(event: TrajectoryEvent)` |
| LangGraph (Phase 6) | `LangGraphTrajectoryAdapter` + `EventCollector` (`HttpApiEventCollector`, `InMemoryEventCollector`); demo: `demos/langgraph_agent/` |
| New features | Register in `features/registry.py` + YAML version |
| New calibrator | `CalibratorProtocol.fit/predict` |
| Verifier tool | `VerifierProtocol.verify(trajectory) -> bool` |
| Human escalation | `EscalationSink` (log file default) |

---

## 14. Testing strategy

| Layer | Tests |
|-------|-------|
| Schema | Invalid payloads rejected |
| Features | Golden trajectories → expected feature dict |
| Calibration | ECE improves vs baseline on fixture data |
| GAC | Train A+B, test C without refit |
| API | httpx TestClient ingest + score |
| Integration | End-to-end synthetic run → report generated |

See `docs/PROMPTS.md` for per-phase test requirements.
