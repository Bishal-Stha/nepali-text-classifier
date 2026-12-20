# Nepali Text Classifier

A lightweight Nepali (Devanagari) 3-class sentiment classifier (`positive`, `negative`, `neutral`) with Unicode preprocessing, script detection, classical TF-IDF baselines, a second comparison model, error analysis, and a FastAPI inference demo.

## Status

Scaffolding in progress. Dataset, baselines, evaluation metrics, error analysis, and API will be added next.

## Planned Layout

- `data/` — prototype Nepali sentiment dataset, dataset card JSON, and fixed split indices
- `src/` — Unicode cleaner & script detector, baseline & comparison models, evaluation, error analysis, optional Hugging Face fine-tuning script
- `app/` — FastAPI inference service (`/health`, `/predict`)
- `tests/` — pytest suite covering preprocessing, splits, model quality, and API behavior
- `results/` — metrics JSON, confusion matrix chart, and error breakdown
