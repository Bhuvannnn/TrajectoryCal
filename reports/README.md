# Reports (generated locally)

Large outputs are gitignored. Regenerate from the repo root:

```bash
python scripts/train_calibrator.py
python scripts/evaluate.py              # → reports/metrics.json
python scripts/evaluate_ood.py          # → reports/ood_metrics.json
python scripts/generate_model_card.py   # → reports/model_card.md, reports/model_card.html
```

Committed **templates** (example shape + last run values): `reports/templates/*.example.json`.

Figures land in `reports/figures/` (also gitignored).
