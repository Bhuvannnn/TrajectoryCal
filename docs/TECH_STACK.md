# TrajectoryCal — Tech Stack (Zero-Cost / OSS)

This document replaces the initial brainstorm stack with **free, self-hostable, resume-appropriate** choices. Paid services are **optional** and marked clearly.

---

## 1. Stack summary

| Layer | Choice | Why | Alternatives considered |
|-------|--------|-----|-------------------------|
| Language | **Python 3.11+** | ML + agent ecosystem | — |
| Package mgr | **uv** or **pip** + `pyproject.toml` | Standard, fast with uv | Poetry (heavier) |
| Validation | **Pydantic v2** | Schema + API models | dataclasses |
| ML | **scikit-learn** | L1 logistic, isotonic, metrics | XGBoost (heavier) |
| Optional ML | **LightGBM** | Small tree benchmark | Only behind flag |
| Agent demo | **LangGraph** + **LangChain** | Industry-relevant adapter | CrewAI (phase 10+) |
| API | **FastAPI** + **uvicorn** | Async, OpenAPI docs | Flask |
| Config | **pydantic-settings** | Typed env config | dynaconf |
| DB (default) | **SQLite** + SQLAlchemy 2 | Zero setup | — |
| DB (optional) | **PostgreSQL 16** (Docker) | Production story | — |
| Analytics DB | **Skip for v1** | Resume project volume | ClickHouse optional profile |
| Tracing | **OpenTelemetry Python** | Standard, framework-agnostic | — |
| Trace UI | **Jaeger** (Docker) | Free, lighter than full LGTM | Langfuse (heavier compose) |
| Metrics | **prometheus_client** | Simple counters/histograms | — |
| Dashboards | **Grafana OSS** (Docker) | Resume keyword + visuals | — |
| ML monitoring reports | **Evidently OSS** | Drift + custom metrics in reports | WhyLabs (paid) |
| Plots | **matplotlib** + **seaborn** | Model card diagrams | plotly (optional) |
| Tests | **pytest** + **pytest-cov** | Standard | unittest |
| Lint/format | **ruff** + **mypy** (strict core) | Fast CI | black+flake8 |
| CI | **GitHub Actions** | Free for public repos | — |
| Containers | **Docker Compose** | One-command demo | K8s (out of v1) |
| LLM (demo default) | **Mock** | Zero RAM/API; CI-friendly | — |
| LLM (optional cloud) | **Groq** or **Google AI Studio** | Free tiers; no local inference | OpenAI paid |

---

## 2. Removed or deferred (from original brainstorm)

| Original | Decision |
|----------|----------|
| **ClickHouse** | Defer to optional `docker/compose.clickhouse.yml` — overkill until >100k trajectories |
| **K8s** | Document only; not required for GitHub demo |
| **Evidently Cloud** | Use OSS library only; no account required |
| **Langfuse** | Optional Phase 10 — pulls Postgres+ClickHouse+Redis; heavy for MVP |
| **Paid Grafana Cloud** | Use self-hosted Grafana in Compose |
| **Base14 / Coralogix** | Commercial observability — not used |
| **Ollama / local 7B+** | Not default — heavy on 8GB Macs; use mock or cloud free tier |

---

## 3. Core Python dependencies (`pyproject.toml` target)

```toml
# Production
pydantic>=2.6
pydantic-settings>=2.2
numpy>=1.26
scikit-learn>=1.4
joblib>=1.3
fastapi>=0.115
uvicorn[standard]>=0.30
sqlalchemy>=2.0
httpx>=0.27
pyyaml>=6.0
matplotlib>=3.8
seaborn>=0.13
prometheus-client>=0.20
opentelemetry-api>=1.24
opentelemetry-sdk>=1.24
opentelemetry-exporter-otlp>=1.24

# Agent demo (optional extra: [demo])
langgraph>=0.2
langchain-core>=0.3
langchain-openai>=0.2
langchain-google-genai>=2.0

# Dev
pytest>=8.0
pytest-cov>=5.0
pytest-asyncio>=0.23
ruff>=0.4
mypy>=1.10
evidently>=0.4.30
```

**Optional extras:**

```toml
[project.optional-dependencies]
trees = ["lightgbm>=4.3"]
postgres = ["psycopg[binary]>=3.1"]
embeddings = ["sentence-transformers>=3.0"]  # contradiction v2 only
demo = ["langgraph", "langchain-openai", "langchain-google-genai"]
```

---

## 4. Observability stack (minimal vs full)

### Minimal (recommended for daily dev)

- JSONL event dump: `logs/trajectories.jsonl`
- SQLite store
- Model card HTML in `reports/`

### Full (optional `docker compose --profile observability`)

| Service | Image | Port | Cost |
|---------|-------|------|------|
| Postgres | `postgres:16-alpine` | 5432 | Free |
| Prometheus | `prom/prometheus` | 9090 | Free |
| Grafana | `grafana/grafana-oss` | 3000 | Free |
| Jaeger | `jaegertracing/all-in-one` | 16686 | Free |

**Do not run** Langfuse + ClickHouse + Grafana + Postgres together on a laptop unless you have 16GB+ RAM — use profiles.

---

## 5. LLM strategy (no spend)

### Primary: Mock LLM (default)

Set `TRAJECTORYCAL_LLM_MODE=mock` (default in `.env.example`).

- No API keys, no local model load — ideal for M1 Air 8GB and CI
- Demo agent returns deterministic scripted responses; still emits full trajectory events
- Calibration training uses **synthetic trajectories** — does not need a real LLM

```bash
python demos/langgraph_agent/run_demo.py --mock
```

### Optional: cloud free tiers (real LLM for demos / recordings)

Use only when you want a “live” LangGraph run. Never required for core development.

| Provider | Env vars | Notes |
|----------|----------|-------|
| **Groq** | `TRAJECTORYCAL_LLM_MODE=groq`, `GROQ_API_KEY`, `GROQ_MODEL` | Fast; [console.groq.com](https://console.groq.com) free tier |
| **Google AI Studio** | `TRAJECTORYCAL_LLM_MODE=google`, `GOOGLE_API_KEY`, `GOOGLE_MODEL` | Gemini; [aistudio.google.com](https://aistudio.google.com/apikey) free tier |

Implementation (Phase 6): `langchain-openai` with Groq `base_url`, or `langchain-google-genai` for Gemini.

Logprobs are often unavailable on these APIs — use **proxy confidence** features (see DESIGN_PATTERNS.md).

### Not recommended for this project

| Option | Why |
|--------|-----|
| Ollama 7B+ on 8GB RAM | Swapping / UI freezes on M1 Air |
| Paid OpenAI without free credits | Violates $0 default |

**Rule:** Demo and CI must pass with **mock only** — no API keys required.

---

## 6. Calibration libraries

Use **sklearn** built-ins:

- `sklearn.linear_model.LogisticRegression(penalty='l1', solver='liblinear')`
- `sklearn.calibration.CalibratedClassifierCV` or `IsotonicRegression` on validation scores
- `sklearn.metrics.brier_score_loss`, custom ECE function (no extra dep)

Reference implementation for ECE: Guo et al. 2017 — 15 equal-width bins.

---

## 7. Evidently usage (OSS only)

Use for **offline** reports, not mandatory live service:

```python
# Example pattern in reporting/drift_report.py
from evidently import Report
from evidently.metrics import DatasetDriftMetric
```

Generate HTML alongside model card when comparing train vs OOD feature distributions.

---

## 8. GitHub Actions (free CI)

```yaml
# .github/workflows/ci.yml (to be created Phase 0)
- ruff check
- mypy src/trajectorycal
- pytest --cov=trajectorycal --cov-fail-under=80
```

No secrets required for CI — use synthetic fixtures only.

---

## 9. Version pins policy

- Pin **major.minor** in `pyproject.toml` ranges, lock with `uv.lock` or `requirements-lock.txt` in Phase 0
- Upgrade monthly; run full test suite

---

## 10. Hardware expectations

| Profile | RAM | Disk |
|---------|-----|------|
| Core dev (SQLite, mock LLM, no Docker) | 4 GB | 2 GB |
| Full compose observability | 8–16 GB | 10 GB |
| Cloud LLM demo (Groq/Gemini) | 4 GB+ | negligible (network only) |

---

## 11. References

- Paper: [Agentic Confidence Calibration](https://arxiv.org/abs/2601.15778)
- LangGraph: https://langchain-ai.github.io/langgraph/
- OpenTelemetry Python: https://opentelemetry.io/docs/languages/python/
- Evidently OSS: https://github.com/evidentlyai/evidently
- Langfuse self-host (optional): https://langfuse.com/self-hosting
