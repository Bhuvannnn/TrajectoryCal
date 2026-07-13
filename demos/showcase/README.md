# TrajectoryCal — Interview Showcase UI

One-click demo for interviews: pick a preset agent run, play the trajectory, see live **P(success)** and policy.

## Prerequisites

```bash
source .venv/bin/activate
python scripts/generate_synthetic.py --count 100   # if needed
python scripts/train_calibrator.py                 # if artifacts/ missing
```

## Run

```bash
python demos/showcase/run.py
```

Opens **http://127.0.0.1:8765** in your browser.

## Flow in the UI

1. **Left** — choose one of 4 static runs (clean success, tool failure, contradiction, plan churn)
2. **Center** — **Play full flow** animates events step-by-step (or **Score now** skips animation)
3. **Right** — **P(success)**, policy action, comparison vs last-step confidence, top features

## Rebuild fixtures

```bash
python demos/showcase/build_runs.py
```

Scenarios use **mixed signals** (partial tool failure, plan churn, low confidence) so P(success) spreads across ~12%–83% — not all 0% / 100%. Pure synthetic failure modes often score exactly 0 with the trained calibrator.

## Interview script (~30 sec)

> "I pick an agent run — you see the event trajectory: plans, LLM calls, tools. TrajectoryCal extracts process features, outputs calibrated P(success), and a policy like stop or continue. Compare that to last-step confidence alone on the right."
