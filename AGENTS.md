# AGENTS.md — Cursor / AI agent instructions for TrajectoryCal

This file guides **any AI agent** (Cursor, subagents, CI bots) working in this repository.

## Project mission

Build **TrajectoryCal**: trajectory-level confidence calibration for AI agents (HTC + GAC inspired). See [docs/PRD.md](docs/PRD.md).

## Before writing code

1. Read the **current phase** in [docs/PROMPTS.md](docs/PROMPTS.md) — do not skip ahead.
2. Follow [docs/DESIGN_PATTERNS.md](docs/DESIGN_PATTERNS.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
3. Use stack from [docs/TECH_STACK.md](docs/TECH_STACK.md) — **no paid services** unless user explicitly opts in.

## Implementation order

Execute phases **0 → 9** sequentially. Each phase ends with tests passing and a short changelog entry in the phase PR.

## Code layout

- Package code: `src/trajectorycal/`
- Tests: `tests/`
- Demos: `demos/`
- Config: `configs/`

## Quality gates (every phase)

```bash
ruff check src tests
mypy src/trajectorycal
pytest
```

## LLM (demo only)

- Default: **mock** (`TRAJECTORYCAL_LLM_MODE=mock`) — no API keys in CI
- Optional: Groq or Google AI Studio free tiers (see `.env.example`)
- Do **not** add Ollama or other local model servers

## Do not

- Commit `.env`, `data/`, `artifacts/`, or API keys
- Add Kubernetes manifests in v1
- Import LangGraph in core modules
- Invent evaluation metrics in README — run `scripts/evaluate.py`

## Parallel work

When using Cursor subagents, split by **module boundary** (see [docs/MCP_AND_AGENTS.md](docs/MCP_AND_AGENTS.md)) — never two agents editing the same file.

## User preferences

- Minimize scope per phase
- Production-quality, readable code over cleverness
- Only commit when user asks
