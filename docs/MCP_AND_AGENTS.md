# TrajectoryCal — MCPs, Connectors & Parallel Agents

How to use **Cursor subagents**, **MCP servers**, and external tools while building this project — without paid services.

---

## 1. When to use parallel agents

| Scenario | Parallelization strategy |
|----------|------------------------|
| Phase 0–1 | **Sequential** — schema is foundation |
| Phase 2 + Phase 5 prep | Split: Agent A = `features/`, Agent B = `policy/` stubs (after schema frozen) |
| Phase 6 + Phase 7 | Split: Agent A = LangGraph demo, Agent B = reporting (after API stable) |
| Phase 8 | **Sequential** — Docker depends on API |

**Rule:** Never assign two agents the same file. Split by directory per `docs/ARCHITECTURE.md`.

### Cursor Task tool map

| subagent_type | Use for |
|---------------|---------|
| `explore` | Read-only codebase search before a phase |
| `shell` | Docker, pytest, training scripts |
| `generalPurpose` | Implement a whole phase module |
| `ci-investigator` | Debug GitHub Actions failures |

Example invocation:

```text
@Task explore — Find all references to TrajectoryEvent in the repo (readonly)
@Task generalPurpose — Implement features/extractor.py per Phase 2 in docs/PROMPTS.md
```

---

## 2. Recommended MCP servers (all optional)

MCPs extend Cursor with external tools. **None are required** to build TrajectoryCal.

| MCP | Purpose for this project | Cost | Setup notes |
|-----|--------------------------|------|-------------|
| **GitHub** | Issues, PRs, CI logs | Free for public repos | `gh` CLI auth |
| **Filesystem** | (built-in) Read/write repo | Free | Default |
| **Brave Search / Web** | Research libs, paper updates | Free tier | Optional |
| **Postgres** | Inspect local Docker DB | Free | Only after Phase 8 profile |
| **Docker** | Manage compose stacks | Free | Docker Desktop |

### Not recommended for MVP (cost / complexity)

- Datadog, Sentry paid tiers
- Commercial LangSmith (use OSS Langfuse only if doing Phase 10+)
- ClickHouse Cloud

---

## 3. Connectors (ingestion integrations)

These are **project adapters**, not Cursor MCPs.

| Connector | Module | Phase | Description |
|-----------|--------|-------|-------------|
| **LangGraph** | `adapters/langgraph.py` | 6 | Primary demo; callbacks → events |
| **OpenTelemetry** | `adapters/otel.py` | 6 | Span attributes + OTLP export |
| **Synthetic** | `adapters/synthetic.py` | 2 | Generator for training data |
| **HTTP ingest** | `api/routes.py` | 5 | Universal fallback for any framework |
| **JSONL file** | `adapters/jsonl.py` | 10+ | Batch import historical traces |

### Future connectors (document only)

| Framework | Notes |
|-----------|-------|
| CrewAI | Step callbacks similar to LangGraph |
| AutoGen | Group chat events map to `human` / `llm_call` |
| LlamaIndex agents | Workflow handler hooks |
| Langfuse export | Import traces → convert to TrajectoryEvent |

---

## 4. OpenTelemetry connector design

```text
Agent (OTel SDK)
  → OTLP (localhost:4317)
  → Jaeger (optional)
  → TrajectoryCal OTel adapter reads spans OR
  → Parallel: LangGraph adapter writes TrajectoryEvent directly (simpler for MVP)
```

**MVP path:** LangGraph adapter → FastAPI `/v1/events` (no collector required).

**Full path:** Enable `OTEL_EXPORTER_OTLP_ENDPOINT` + Jaeger profile in Docker.

---

## 5. Parallel agent workflow (example Phase 2)

```mermaid
sequenceDiagram
    participant You
    participant Lead as Lead Agent
    participant F as Features Agent
    participant T as Tests Agent

    You->>Lead: Start Phase 2
    Lead->>F: Implement features/* per PROMPTS.md
    Lead->>T: Write tests/fixtures + golden tests
    F-->>Lead: PR ready features/
    T-->>Lead: PR ready tests/
    Lead->>Lead: Merge conflicts, run pytest
    You->>Lead: Approve Phase 2 complete
```

**Lead agent checklist:**

1. Freeze `schema/` and `configs/features_v1.yaml` first
2. Dispatch subagents with **readonly** flag for exploration
3. Integrate outputs; run `pytest` locally

---

## 6. CI / GitHub connector

Use `gh` CLI (per user rules) for PRs:

```bash
gh pr create --title "feat: Phase 2 HTC feature extraction" --body "..."
gh run list --limit 5
gh run view <id> --log-failed
```

Subagent `ci-investigator` when Actions fail.

---

## 7. Evidently + Grafana connector (reporting)

Not MCP — run as scripts:

```bash
python scripts/generate_model_card.py
# Evidently HTML embedded in reports/drift.html
docker compose --profile observability up -d
# Grafana http://localhost:3000 (admin/admin — change in compose)
```

Prometheus scrapes `trajectorycal-api:8000/metrics`.

---

## 8. LLM connector (demo only)

| Mode | Connector | Env |
|------|-----------|-----|
| **Mock** (default) | `demos/langgraph_agent/mock_llm.py` | `TRAJECTORYCAL_LLM_MODE=mock` |
| Groq | `langchain-openai` + Groq base URL | `GROQ_API_KEY`, `GROQ_MODEL` |
| Google | `langchain-google-genai` | `GOOGLE_API_KEY`, `GOOGLE_MODEL` |

**Calibration does not call LLMs** — only the demo agent does. CI always uses mock.

---

## 9. Security notes for MCP / agents

- Do not paste API keys into agent prompts
- Use `.env` locally; agents read via settings module only
- When using GitHub MCP, scope to this repo only
- Redact PII from trajectory payloads in adapters

---

## 10. Quick reference: what to enable in Cursor

**Minimum (recommended):**

- Project rules: `.cursor/rules/*.mdc`
- `AGENTS.md` (root)
- No MCPs required

**Comfortable setup:**

- GitHub MCP or `gh` CLI skill
- Docker running for Phase 8+

**Power user (Phase 10+):**

- Postgres MCP pointing at local compose
- Langfuse self-hosted in `third_party/langfuse` (gitignored clone)
