# Contributing to TrajectoryCal

Thanks for your interest. This repo is built **phase by phase** — please align with [docs/PROMPTS.md](docs/PROMPTS.md) and [AGENTS.md](AGENTS.md).

## Workflow

1. **Pick a phase** (or a small fix within the current phase scope) from [docs/PROMPTS.md](docs/PROMPTS.md).
2. Read [docs/DESIGN_PATTERNS.md](docs/DESIGN_PATTERNS.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
3. Implement with tests; do not skip ahead to later phases in the same PR unless maintainers agree.
4. Run quality gates locally:

```bash
uv pip install -e ".[dev,demo]"
ruff check src tests
mypy src/trajectorycal
pytest
```

5. Open a PR using the [pull request template](.github/PULL_REQUEST_TEMPLATE.md).

## Branch naming

- `phase-N-short-description` — e.g. `phase-5-fastapi-policy`
- `fix/issue-short-description` — bugfixes

## Code rules

- **Hexagonal core:** `features`, `calibration`, `gac`, `policy` must not import FastAPI, LangGraph, or SQLAlchemy.
- **Feature keys:** `tc_feat_*` only; config via `TRAJECTORYCAL_*` env vars.
- **Metrics in README:** run `scripts/evaluate.py` — do not invent ECE/Brier/AUROC numbers.
- **No secrets:** never commit `.env`, `data/`, `artifacts/`, or API keys.

## Commits

Conventional style preferred: `feat:`, `fix:`, `docs:`, `test:`.

## Questions

Open a GitHub issue with the phase number and a link to the acceptance criteria block in PROMPTS.md.
