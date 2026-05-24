# TrajectoryCal

**A lightweight, interpretable confidence layer for AI agents** — predicts when an agent is likely wrong using process signals from the full execution trajectory.

Inspired by [Agentic Confidence Calibration (HTC + GAC)](https://arxiv.org/abs/2601.15778). This repository is an **educational, resume-grade implementation**: production-quality structure, zero paid services, and phased build prompts for Cursor.

**LLM for demos:** mock by default (no API keys, Mac-friendly). Optional free-tier [Groq](https://console.groq.com) or [Google AI Studio](https://aistudio.google.com/apikey) when you want a live agent — see [docs/TECH_STACK.md](docs/TECH_STACK.md#5-llm-strategy-no-spend).

## What it does

1. **Ingests** standardized trajectory events from agent frameworks (LangGraph demo included).
2. **Extracts** process-level features (step stability, tool errors, plan churn, contradictions, retrieval volatility, etc.).
3. **Calibrates** success probability with an interpretable model (L1 logistic regression by default).
4. **Transfers** across domains via **GAC** — domain-agnostic feature standardization without retraining.
5. **Acts** at runtime: escalate, verify, request data, or stop based on confidence thresholds.
6. **Reports** calibration quality (ECE, reliability diagrams, failure-mode clusters) in a model-card style.

## Documentation map

| Document | Purpose |
|----------|---------|
| [docs/PRD.md](docs/PRD.md) | Product requirements, scope, success metrics |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, modules, data flow |
| [docs/TECH_STACK.md](docs/TECH_STACK.md) | Free/OSS stack choices and alternatives |
| [docs/DESIGN_PATTERNS.md](docs/DESIGN_PATTERNS.md) | Code quality, patterns, conventions |
| [docs/PROMPTS.md](docs/PROMPTS.md) | **Phased Cursor prompts** — build the project step by step |
| [docs/MCP_AND_AGENTS.md](docs/MCP_AND_AGENTS.md) | MCPs, parallel agents, connectors |
| [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) | What to skim + local setup checklist |

## Quick start (after implementation)

```bash
# See docs/SETUP_GUIDE.md for full prerequisites
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
docker compose up -d   # optional: Postgres + Grafana
```

## Project status

**Phases 0–3 implemented** (scaffold, schema/store, features, calibrator train/eval). See [docs/PROMPTS.md](docs/PROMPTS.md) for next phases (GAC, API, demo).

### Evaluation metrics (synthetic val split, `n=20`)

Computed by `python scripts/evaluate.py` from `data/synthetic/` — **not** resume bullets until you re-run on your held-out set:

| Scorer | ECE ↓ | Brier ↓ | AUROC ↑ |
|--------|-------|---------|---------|
| Logistic calibrator (L1 + isotonic) | **0.00** | **0.00** | **1.00** |
| Last-step confidence baseline | 0.53 | 0.38 | 0.67 |
| Step-count heuristic | 0.40 | 0.25 | 0.50 |

**ECE improvement vs last-step baseline:** 100% relative (0.53 → 0.00 on this small synthetic validation split).

Reproduce: `python scripts/train_calibrator.py` then `python scripts/evaluate.py` → `reports/metrics.json` and `reports/figures/reliability_diagram.png`.

## License

MIT (see [LICENSE](LICENSE) when added).

## Citation

If you extend this work, cite the original paper:

```bibtex
@article{zhang2026agentic,
  title={Agentic Confidence Calibration},
  author={Zhang, Jiaxin and Xiong, Caiming and Wu, Chien-Sheng},
  journal={arXiv preprint arXiv:2601.15778},
  year={2026}
}
```
