# TrajectoryCal — Setup Guide

What to skim, how to install, and how to verify the project end-to-end.

---

## 1. What to skim (15–30 minutes)

| Priority | Document | Skim for |
|----------|----------|----------|
| 1 | [README.md](../README.md) | Quickstart, metrics, architecture |
| 2 | [PRD.md](PRD.md) | Goals, non-goals |
| 3 | [ARCHITECTURE.md](ARCHITECTURE.md) | Modules, data flow |
| 4 | [DESIGN_PATTERNS.md](DESIGN_PATTERNS.md) | Code conventions |
| 5 | [TECH_STACK.md](TECH_STACK.md) | Dependencies, LLM modes |
| 6 | [PROMPTS.md](PROMPTS.md) | How the repo was built phase by phase |

---

## 2. Prerequisites

| Tool | Version | Install (macOS) |
|------|---------|-----------------|
| Python | 3.11+ | `brew install python@3.11` |
| Git | 2.x | Xcode CLI or brew |
| uv (recommended) | latest | `brew install uv` |
| Docker Desktop | Phase 8 optional | https://www.docker.com/products/docker-desktop/ |

---

## 3. Initial setup

```bash
cd TrajectoryCal

uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev,demo]"

cp .env.example .env
mkdir -p data/synthetic artifacts reports/figures logs
```

---

## 4. Quality gates

```bash
ruff check src tests
mypy src/trajectorycal
pytest
# Optional coverage (matches CI artifact):
pytest --cov=trajectorycal --cov-report=term-missing
```

---

## 5. ML pipeline

```bash
python scripts/generate_synthetic.py --count 100
python scripts/train_calibrator.py
python scripts/evaluate.py
python scripts/evaluate_ood.py
python scripts/generate_model_card.py
```

Outputs (gitignored except templates): `reports/metrics.json`, `reports/ood_metrics.json`, `reports/model_card.md`, `reports/figures/*.png`.

---

## 6. API

```bash
uvicorn trajectorycal.api.app:app --host 127.0.0.1 --port 8000 --reload
```

| Check | URL |
|-------|-----|
| Health | http://127.0.0.1:8000/health |
| OpenAPI | http://127.0.0.1:8000/docs |
| Metrics | http://127.0.0.1:8000/metrics |

Ingest + score example: see README quickstart or `tests/fixtures/events/minimal_trace.json`.

---

## 7. LangGraph demo (mock LLM)

```bash
# API must be running
python demos/langgraph_agent/run_demo.py --mock
```

Uses a unique `trace_id` per run; check logs for the id, then `GET /v1/trajectories/{trace_id}`.

Optional live LLMs: set `TRAJECTORYCAL_LLM_MODE=groq` or `google` in `.env` (see [TECH_STACK.md](TECH_STACK.md)).

---

## 8. Docker (Phase 8)

Default: **API + SQLite** in one container.

```bash
docker compose -f docker/compose.yml up --build -d trajectorycal-api
docker compose -f docker/compose.yml ps
curl http://localhost:8000/health
```

### Observability profile

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4317 \
  docker compose -f docker/compose.yml --profile observability up --build -d
```

| UI | URL | Login |
|----|-----|-------|
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |
| Jaeger | http://localhost:16686 | — |

Import dashboard folder **TrajectoryCal** in Grafana. Generate traffic with `run_demo.py --mock` so panels show data.

### Postgres profile

```bash
docker compose -f docker/compose.yml --profile postgres up -d postgres
```

Postgres is provisioned for a future store adapter; API still uses SQLite in v1.

### Docker smoke test

```bash
RUN_DOCKER_SMOKE=1 pytest tests/smoke/test_dockerfile.py -v
```

---

## 9. Verification checklist (~30 min)

- [ ] `pytest` passes (60+ tests)
- [ ] `scripts/evaluate.py` writes `reports/metrics.json`
- [ ] `scripts/generate_model_card.py` writes `reports/model_card.md`
- [ ] `curl http://127.0.0.1:8000/health` after starting API
- [ ] `python demos/langgraph_agent/run_demo.py --mock` completes
- [ ] (Optional) Docker API healthy on port 8000

---

## 10. Troubleshooting

| Issue | Fix |
|-------|-----|
| `mypy` / import errors | `uv pip install -e ".[dev,demo]"` from repo root |
| Docker build: configs not found | Pull latest; uses `TRAJECTORYCAL_CONFIG_DIR` in Dockerfile |
| Jaeger image pull failed | Use tag `1.76.0` (see `docker/compose.yml`) |
| Demo 409 on re-run | Expected — new `trace_id` per run or `rm data/trajectorycal.db` |
| Grafana empty | Run demo/API traffic; set time range to Last 15 minutes |
| Low ECE on synthetic data | Expected on small/separable synthetic set — see model card limitations |

---

## 11. Contributing

See [CONTRIBUTING.md](../CONTRIBUTING.md) and [.github/PULL_REQUEST_TEMPLATE.md](../.github/PULL_REQUEST_TEMPLATE.md).
