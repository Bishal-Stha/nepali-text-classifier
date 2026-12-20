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

## Status

Baselines and comparison models are trained and saved locally (`artifacts/best_model.joblib`, gitignored). Full evaluation, confusion matrices, and optional HF fine-tuning script are next.

## Planned Layout

- `data/` — prototype Nepali sentiment dataset, dataset card JSON, and fixed split indices
- `src/` — Unicode cleaner & script detector, baseline & comparison models, evaluation, error analysis, optional Hugging Face fine-tuning script
- `app/` — FastAPI inference service (`/health`, `/predict`)
- `tests/` — pytest suite covering preprocessing, splits, model quality, and API behavior
- `results/` — metrics JSON, confusion matrix chart, and error breakdown
