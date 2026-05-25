# TrajectoryCal — Setup Guide

What **you** should do locally, what to **skim** in the docs, and how to **start building** with Cursor.

---

## 1. What to skim (15–30 minutes)

Read in this order — depth over breadth:

| Priority | Document | Skim for |
|----------|----------|----------|
| 1 | [README.md](../README.md) | Elevator pitch |
| 2 | [PRD.md](PRD.md) | Goals, non-goals, success metrics |
| 3 | [ARCHITECTURE.md](ARCHITECTURE.md) | Module diagram, data flow |
| 4 | [PROMPTS.md](PROMPTS.md) | Phase 0 prompt — your first build step |
| 5 | [TECH_STACK.md](TECH_STACK.md) | Install list |
| 6 | [DESIGN_PATTERNS.md](DESIGN_PATTERNS.md) | Skim before reviewing AI-generated code |

**Defer until needed:** MCP_AND_AGENTS.md (Phase 6+), Docker sections (Phase 8).

---

## 2. Prerequisites (install once)

### Required

| Tool | Version | Install (macOS) |
|------|---------|-----------------|
| Python | 3.11+ | `brew install python@3.11` |
| Git | 2.x | Xcode CLI or brew |
| uv (recommended) | latest | `brew install uv` |

### Optional (by phase)

| Tool | When | Install |
|------|------|---------|
| Docker Desktop | Phase 8 | https://www.docker.com/products/docker-desktop/ |
| `gh` CLI | PRs | `brew install gh` |

### Accounts (all optional / free)

- **GitHub** — host public repo (free)
- **Groq** or **Google AI Studio** — only if you want a live LLM demo (not required; mock is default)

---

## 3. Initial project setup (your actions)

Run from repo root:

```bash
cd /Users/bhuvanshah/Documents/GitHub/TrajectoryCal

# 1. Python environment
uv venv .venv
source .venv/bin/activate
# After Phase 0 exists:
# uv pip install -e ".[dev]"

# 2. Environment file
cp .env.example .env
# Default TRAJECTORYCAL_LLM_MODE=mock — add Groq/Google keys only if needed

# 3. Data directories (gitignored)
mkdir -p data/synthetic artifacts reports/figures logs

# 4. GitHub repo (if not created)
gh repo create TrajectoryCal --public --source=. --remote=origin
# or link existing remote
```

---

## 4. Cursor setup

### 4.1 Rules

Rules live in `.cursor/rules/` (created with this doc set). They auto-apply when matching files are open.

### 4.2 AGENTS.md

Cursor reads root `AGENTS.md` for repo-wide agent behavior.

### 4.3 First chat message

Copy into Cursor:

```text
Read AGENTS.md and docs/PROMPTS.md. Execute Phase 0 only. Stop when tests pass and show me the file tree.
```

### 4.4 Per-phase workflow

1. Open `docs/PROMPTS.md` → copy phase prompt
2. Let agent implement
3. You run: `ruff check src tests && mypy src/trajectorycal && pytest`
4. Review diff against `DESIGN_PATTERNS.md`
5. Commit (when ready): `git commit -m "feat: phase N - <title>"`

---

## 5. LLM setup (Phase 6) — mock default

**Default (no setup):** mock LLM — works on any Mac, no API keys.

```bash
python demos/langgraph_agent/run_demo.py --mock
```

**Optional — Groq** (free tier, good for a “real” demo recording):

1. Create key at https://console.groq.com  
2. In `.env`: `TRAJECTORYCAL_LLM_MODE=groq`, `GROQ_API_KEY=...`, `GROQ_MODEL=llama-3.1-8b-instant`  
3. Run: `python demos/langgraph_agent/run_demo.py`

**Optional — Google AI Studio** (Gemini free tier):

1. Create key at https://aistudio.google.com/apikey  
2. In `.env`: `TRAJECTORYCAL_LLM_MODE=google`, `GOOGLE_API_KEY=...`, `GOOGLE_MODEL=gemini-2.0-flash`  
3. Run: `python demos/langgraph_agent/run_demo.py`

You do **not** need Ollama or any local model server for this project.

---

## 6. Docker setup (Phase 8)

Default stack: **API + SQLite** (no Postgres required for the API today).

```bash
# From repo root — build and run API (health: http://localhost:8000/health)
docker compose -f docker/compose.yml up --build trajectorycal-api

# Detached
docker compose -f docker/compose.yml up --build -d trajectorycal-api
docker compose -f docker/compose.yml ps
curl http://localhost:8000/health
```

### Optional profile: Postgres 16

Provisions a Postgres instance for future `TRAJECTORYCAL_STORE_BACKEND=postgres` work. The API still uses SQLite by default.

```bash
docker compose -f docker/compose.yml --profile postgres up -d postgres
```

Connection string (when Postgres store is enabled):  
`postgresql://trajectorycal:trajectorycal@localhost:5432/trajectorycal`

### Optional profile: observability (Prometheus, Grafana, Jaeger)

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4317 \
  docker compose -f docker/compose.yml --profile observability up --build -d

# UIs
# - API docs:     http://localhost:8000/docs
# - Prometheus:   http://localhost:9090
# - Grafana:      http://localhost:3000  (admin / admin)
# - Jaeger:       http://localhost:16686
```

Import the **TrajectoryCal** dashboard from `grafana/dashboards/trajectorycal.json` (auto-provisioned when the observability profile is up). Panels:

- Event ingest rate (`trajectorycal_events_ingested_total`)
- Score latency p50/p95 (`trajectorycal_score_latency_seconds`)
- Policy action rate (`trajectorycal_scores_total`)

OpenTelemetry: set `OTEL_EXPORTER_OTLP_ENDPOINT` (see above) so spans export to Jaeger.

### Docker smoke test (optional)

```bash
RUN_DOCKER_SMOKE=1 pytest tests/smoke/test_dockerfile.py -v
```

CI does not run this by default (documented manual / main-branch check).

### Tear down

```bash
docker compose -f docker/compose.yml --profile observability --profile postgres down -v
```

---

## 7. Verification checklist (after Phase 9)

```bash
# Quality
ruff check src tests
mypy src/trajectorycal
pytest --cov=trajectorycal --cov-report=term-missing

# Pipeline
python scripts/generate_synthetic.py
python scripts/train_calibrator.py
python scripts/evaluate.py
python scripts/evaluate_ood.py
python scripts/generate_model_card.py

# Demo
python demos/langgraph_agent/run_demo.py --mock

# API smoke
uvicorn trajectorycal.api.app:app --port 8000 &
curl http://localhost:8000/health
```

---

## 8. What you should do vs what Cursor does

| You | Cursor / agents |
|-----|----------------|
| Skim docs, approve phases | Write code per PROMPTS.md |
| Install Python, Docker (Phase 8) | Generate modules & tests |
| Run pytest / review diffs | Fix lint errors |
| Fill resume bullets from **real** `reports/metrics.json` | Generate model card template |
| Push to GitHub, open PRs | Suggest commit messages only when asked |
| Decide: SQLite-only vs Postgres profile | Implement both behind settings |

---

## 9. Troubleshooting

| Issue | Fix |
|-------|-----|
| `mypy` import errors | `pip install -e ".[dev]"` from repo root |
| Groq/Google demo fails | Check API key in `.env`; fall back to `--mock` |
| Docker OOM | Disable observability profile; use SQLite only |
| Low ECE on synthetic data | Expected on tiny sets — document in model card limitations |
| Permission on `.cursorignore` | File created via shell; edit normally |

---

## 10. Suggested GitHub README badges (after Phase 0)

```markdown
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![CI](https://github.com/<you>/TrajectoryCal/actions/workflows/ci.yml/badge.svg)
```

---

## 11. Next step

Open Cursor and run **Phase 0** from [PROMPTS.md](PROMPTS.md).

When Phase 0 completes, reply in chat: **"Continue Phase 1"** — do not jump ahead.
