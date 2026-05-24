# TrajectoryCal — Product Requirements Document (PRD)

**Version:** 0.1  
**Status:** Planning  
**Owner:** You (solo / resume project)  
**Reference:** [Agentic Confidence Calibration (arXiv:2601.15778)](https://arxiv.org/abs/2601.15778) — HTC + GAC

---

## 1. Problem statement

AI agents often **fail while appearing confident**. Single-turn calibration (temperature scaling on final answers) misses:

- Compounding errors across steps
- Tool/environment noise
- Plan churn and self-contradiction
- Opaque failure modes in long trajectories

**TrajectoryCal** adds a **process-centric confidence layer**: given a completed (or partial) agent trajectory, output a **calibrated probability of success** and recommended **runtime actions**.

---

## 2. Goals & non-goals

### Goals (MVP → v1)

| ID | Goal | Success signal |
|----|------|----------------|
| G1 | Standardized **trajectory event schema** ingestible from multiple frameworks | LangGraph demo emits valid events |
| G2 | **HTC feature extraction** from trajectories (interpretable, documented features) | Feature vector per trajectory; unit tests |
| G3 | **Calibrated confidence** via sparse logistic regression (default) | ECE ↓ vs last-step baseline on held-out set |
| G4 | **GAC transfer**: standardize features so one calibrator works OOD | Train on domain A, evaluate on B without retrain |
| G5 | **Runtime policy**: escalate / verify / request_data / stop | Policy triggers logged with reason codes |
| G6 | **Model card report**: curves, ECE, Brier, failure clusters | HTML/Markdown report in `reports/` |
| G7 | **Resume-ready repo**: clear README, tests, Docker Compose, no paid deps | GitHub portfolio quality |

### Non-goals (explicitly out of scope for v1)

- Reproducing full paper benchmarks (8 datasets, all frameworks)
- Training foundation models or RL fine-tuning
- Production multi-tenant SaaS, billing, auth beyond API key stub
- Kubernetes deployment (documented as Phase 10+ optional)
- ClickHouse as **required** dependency (optional compose profile)
- Legal/compliance certification

---

## 3. Users & use cases

| Persona | Need |
|---------|------|
| **You (builder)** | Understand HTC/GAC deeply; demo on GitHub |
| **Hiring reviewer** | Skim architecture + metrics in 10 minutes |
| **Future you** | Plug into a real agent with minimal adapter code |

**Primary use cases**

1. **Offline calibration:** Collect trajectories + labels → train calibrator → evaluate ECE/AUROC.
2. **Online scoring:** Stream events → score at step *k* or at end → trigger policy.
3. **Debugging:** Inspect top weighted features for failed/high-confidence-wrong runs.

---

## 4. Functional requirements

### 4.1 Event schema (`TrajectoryEvent`)

Minimum fields (see ARCHITECTURE.md for full JSON schema):

- `trace_id`, `run_id`, `step_index`, `timestamp`
- `event_type`: `llm_call` | `tool_call` | `tool_result` | `plan_update` | `retrieval` | `human` | `system`
- `payload`: type-specific (tool name, error flag, token/logprob summary if available, retrieval doc ids/hash)
- `metadata`: framework (`langgraph`), model id, latency_ms

### 4.2 Feature extraction (HTC-inspired)

**Macro (cross-step)**

- Step count, tool call count, error rate, retry count
- Confidence trajectory: mean, std, slope, min, max (from logprobs or proxy scores)
- Plan churn: count of plan revisions / unique plan hashes
- Self-contradiction: embedding or heuristic mismatch between consecutive “belief” states (v1: keyword/heuristic; v2: optional embedding)

**Micro (intra-step)**

- Token/logprob volatility per LLM step (when available)
- Tool latency variance

**Structural**

- Position features: early-step vs late-step error density
- Retrieval volatility: unique doc count, overlap between steps

All features must be **computable without labels** at inference time.

### 4.3 Calibrator

- Default: **L1-regularized logistic regression** (`sklearn`) + optional **isotonic** post-calibration on validation fold
- Optional: small **LightGBM** (max_depth ≤ 4) behind feature flag for comparison only
- Output: `p_success ∈ [0,1]` + top-|w| feature contributions

### 4.4 GAC (General Agent Calibrator)

- **Feature standardization:** robust scaler fit on multi-domain training mix (median/IQR)
- **Feature registry:** versioned list with stable names (`tc_feat_*`)
- **No retrain at transfer:** same `joblib` artifact applied to new domain after standardization

### 4.5 Runtime actions

| Action | Trigger (default) | Behavior |
|--------|-------------------|----------|
| `continue` | `p ≥ 0.65` | No intervention |
| `request_data` | `0.50 ≤ p < 0.65` | Log + optional prompt to agent |
| `run_verifier` | `0.35 ≤ p < 0.50` | Call pluggable verifier (rule-based demo) |
| `escalate_human` | `0.15 ≤ p < 0.35` | Queue for human review |
| `stop` | `p < 0.15` | Halt agent with reason |

Thresholds configurable via env / YAML.

### 4.6 Evaluation & model card

Metrics (required in reports):

- **ECE** (15 bins default)
- **Brier score**
- **AUROC** (discrimination)
- Reliability diagram (matplotlib → PNG)
- Failure mode clustering (k-means on feature space, k=5 demo)

Baselines to beat on your demo data:

1. **Last-step confidence** (final LLM self-score or mean logprob)
2. **Trajectory length heuristic** (more steps → lower p)

---

## 5. Non-functional requirements

| Area | Requirement |
|------|-------------|
| Cost | $0 recurring — mock LLM + OSS; optional Groq/Gemini free tiers |
| Latency | Feature + score < 50ms for trajectories ≤ 50 steps (CPU) |
| Modularity | Hexagonal: domain core has no FastAPI/LangGraph imports |
| Test coverage | ≥ 80% on `trajectorycal/core` and `features` |
| Docs | Every public module has docstring + architecture cross-link |
| License | MIT |

---

## 6. Data strategy (resume project)

You need **labeled trajectories** `(trajectory, y_success)`.

**Recommended free path:**

1. **Synthetic generator** (built-in): controllable failure modes → labels for tests + training.
2. **Public traces:** export from LangGraph demo runs with scripted success/failure.
3. **Optional:** subset of open agent benchmarks (e.g. GAIA-lite tasks) — document license.

Target sizes:

- Train: 500–2,000 trajectories (synthetic + demo)
- Val: 200
- OOD test: 200 from different task template (GAC eval)

---

## 7. Milestones (maps to PROMPTS.md)

| Phase | Deliverable | Est. effort |
|-------|-------------|-------------|
| 0 | Repo scaffold, CI, package layout | 0.5 day |
| 1 | Event schema + in-memory store | 1 day |
| 2 | Feature extraction + tests | 2 days |
| 3 | Train/eval calibrator + baselines | 1.5 days |
| 4 | GAC standardization + OOD eval | 1 day |
| 5 | Policy engine + FastAPI | 1 day |
| 6 | LangGraph demo + adapter | 1.5 days |
| 7 | Reports / model card | 1 day |
| 8 | Docker Compose (Postgres, Grafana optional) | 0.5 day |
| 9 | Polish README, diagrams, resume metrics | 0.5 day |

**Total:** ~10–12 focused days with Cursor assistance.

---

## 8. Success metrics (for resume bullets)

Fill in **X** and **Y** after Phase 3+ evaluation on your held-out set:

- *"Improving failure discrimination (AUROC) by **X%** vs last-step confidence baseline"*
- *"Reducing ECE from **A** to **B** (Δ = X% relative improvement)"*
- *"End-to-end demo: policy reduced false-complete rate by **Y%** on synthetic OOD tasks"*

Document exact numbers in `reports/model_card.md` — do not invent on the resume.

---

## 9. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| No logprobs from API | Proxy confidence: self-consistency vote fraction or heuristic scores |
| Overfitting on synthetic data | OOD split + L1 regularization + report honest limits |
| Scope creep | PROMPTS.md strict phase gates; no K8s in v1 |
| Langfuse/ClickHouse ops burden | Optional compose profiles; SQLite default |

---

## 10. Open questions (decide during Phase 0)

- [x] Primary LLM: **mock**; optional **Groq** or **Google AI Studio** for live demo
- [ ] Embedding model for contradiction: skip v1 or `sentence-transformers` (local)?
- [ ] Store: SQLite only vs Postgres in Docker?

*Default recommendations are in TECH_STACK.md and SETUP_GUIDE.md.*
