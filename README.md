# Nepali Text Classifier

A lightweight Nepali (Devanagari) 3-class sentiment classifier (`positive`, `negative`, `neutral`) with Unicode preprocessing, script detection, classical TF-IDF baselines, a second comparison model, error analysis, and a FastAPI inference demo.

## Dataset

`data/nepali_sentiment.csv` is a **self-authored educational/prototype corpus** of **288 Nepali sentences** (96 `positive`, 96 `negative`, 96 `neutral`) across 17 everyday domains. It is not a scraped benchmark; full provenance and limitations are recorded in `data/dataset_card.json`.

- **Script mix** (measured by `src/clean.py`): 252 Devanagari (87.5%), 29 Roman Nepali (10.1%), 7 code-mixed Devanagari+Latin (2.4%).
- **Built-in challenges**: 150 standard, 36 Roman/code-mixed, 30 negation, 30 sarcasm/mixed polarity, 24 short 1–3 word replies, and 18 spelling variants.

## Preprocessing Policy (`src/clean.py`)

- Unicode **NFC** normalization so decomposed Devanagari sequences collapse consistently.
- Strips invisible formatting chars (ZWSP, ZWNJ, ZWJ, word joiner, soft hyphen, BOM) so variants like `गर्‍यो` and `गर्यो` match.
- Treats Nepali danda (`।`, `॥`) and punctuation as token separators so adjacent words do not fragment.
- Detects script (`devanagari`, `roman`, `mixed`, `other`) explicitly at both dataset audit time and API inference time.

## Splits & Models

- Fixed-seed stratified 70 / 15 / 15 split saved in `data/split_indices.json` (`train=201`, `val=43`, `test=44`).
- `src/baseline.py` uses `token_pattern=r"\S+"` instead of scikit-learn's default regex so Devanagari vowel signs (matras) never split words apart.
- Models compared on identical splits and 5-fold stratified CV:
  - `dummy_majority` (most-frequent reference)
  - `word_tfidf_logreg` (word 1–2 n-grams + balanced Logistic Regression)
  - `word_char_logreg` (word 1–2 + `char_wb` 3–5 n-grams + balanced Logistic Regression)
  - `word_char_linear_svc` (word 1–2 + `char_wb` 3–5 n-grams + calibrated `LinearSVC`)

## Optional GPU Fine-Tuning (`src/finetune_hf.py`)

A ready-to-run Hugging Face fine-tuning script (defaults tuned for RTX 2050 4 GB VRAM: `batch_size=8`, `grad_accum=2`, `--fp16`, `xlm-roberta-base`) is included for machines with CUDA and extra disk space. It was **not** run in this environment because `/` only has ~3.3 GB free; all published metrics below come from the two local classical pipelines.

## Error Analysis & API Demo

- `src/error_analysis.py` audits all **115 / 288 OOF cross-validation errors** (since held-out test has only 17 / 44 errors, below 30) and writes `results/error_analysis.json` and `results/error_analysis.txt`.
- `app/main.py` serves `GET /health` and `POST /predict`, returning label, class probabilities, detected script, warnings for Roman/code-mixed/empty/emoji-only text, and single-request latency in milliseconds.

## Status

All 13 pytest checks pass locally and CI is configured in `.github/workflows/ci.yml`. Finalizing README with measured metrics, confusion matrix, sample predictions, and limitations next.

## Planned Layout

- `data/` — prototype Nepali sentiment dataset, dataset card JSON, and fixed split indices
- `src/` — Unicode cleaner & script detector, baseline & comparison models, evaluation, error analysis, optional Hugging Face fine-tuning script
- `app/` — FastAPI inference service (`/health`, `/predict`)
- `tests/` — pytest suite covering preprocessing, splits, model quality, and API behavior
- `results/` — metrics JSON, confusion matrix chart, and error breakdown
