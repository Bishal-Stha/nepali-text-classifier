# Nepali Text Classifier

A lightweight 3-class Nepali (Devanagari) sentiment classifier (`positive`, `negative`, `neutral`) with Unicode preprocessing, script detection, classical TF-IDF baselines, a second comparison model, OOF error analysis, and a FastAPI inference demo.

## Live Demo

- **Production API**: https://nepali-text-classifier.vercel.app
- **Health Check**: https://nepali-text-classifier.vercel.app/health
- **Interactive Docs**: https://nepali-text-classifier.vercel.app/docs

```bash
curl -X POST https://nepali-text-classifier.vercel.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "आजको सेवा एकदमै राम्रो र छिटो छ।"}'
```

## Dataset

`data/nepali_sentiment.csv` is a **self-authored educational/prototype corpus** of **288 sentences** (96 `positive`, 96 `negative`, 96 `neutral`) across 17 everyday domains. It is not a scraped benchmark; provenance and limits are documented in `data/dataset_card.json`.

- **Script mix** (measured by `src/clean.py`): 252 Devanagari (87.5%), 29 Roman Nepali (10.1%), 7 code-mixed Devanagari + Latin (2.4%).
- **Built-in challenges**: 150 standard, 36 Roman/code-mixed, 30 negation, 30 sarcasm or mixed polarity, 24 short 1–3 word replies, and 18 spelling variants.
- **Fixed split** (`data/split_indices.json`, seed 42, stratified 70 / 15 / 15): `train=201`, `val=43`, `test=44`.

## Results

All published metrics come from the local classical models trained on identical splits. Adding `char_wb` 3–5 n-grams lifts held-out test macro-F1 by **+7.5 points** over word-only TF-IDF, while running in **< 1 ms** per request.

| Model | Val macro-F1 | Test macro-F1 | 5-fold OOF macro-F1 | OOF Devanagari (n=252) | OOF Roman/Mixed (n=36) | Mean / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| `dummy_majority` | 0.1724 | 0.1609 | 0.2377 | 0.2503 | 0.1395 | 0.022 / 0.028 ms |
| `word_tfidf_logreg` | 0.5554 | 0.5312 | 0.5866 | 0.6096 | 0.3959 | 0.436 / 0.506 ms |
| **`word_char_logreg`** | 0.5497 | **0.6063** | **0.6010** | **0.6312** | 0.3742 | 0.831 / 0.905 ms |
| `word_char_linear_svc` | 0.5061 | **0.6063** | 0.5995 | 0.6294 | 0.3742 | 2.490 / 4.294 ms |

**Per-class held-out test scores (`word_char_logreg`, n=44):**
- `negative`: precision 0.533, recall 0.571, F1 **0.552** (n=14)
- `neutral`: precision 0.812, recall 0.867, F1 **0.839** (n=15)
- `positive`: precision 0.462, recall 0.400, F1 **0.429** (n=15)

![5-Fold OOF Confusion Matrix for word_char_logreg](results/confusion_matrix.png)

## Real Example Predictions (5-Fold OOF, `word_char_logreg`)

| Text | True | Predicted | Confidence | Result |
|---|---|---|---:|---|
| यो रेस्टुरेन्टको मःम र अचार साँच्चै मिठो रहेछ। | `positive` | `positive` | 44.1% | Correct |
| होटलको कोठामा सरसफाइ थिएन र दुर्गन्ध आइरहेको थियो। | `negative` | `negative` | 48.0% | Correct |
| आज दिउँसो काठमाडौँमा हल्का वर्षा हुने सम्भावना छ। | `neutral` | `neutral` | 88.3% | Correct |
| Aaja ko match ma Nepal le dami khelyo, proud moment! | `positive` | `positive` | 52.6% | Correct (`roman`) |
| कुनै गुनासो छैन, सबै व्यवस्था एकदम ठिक छ। | `positive` | `negative` | 39.7% | **Wrong** (`negation`) |

That last failure is classic bag-of-n-grams behavior: `गुनासो` ("complaint") and `छैन` ("not") outweigh `ठिक` ("fine").

## Error Breakdown

The held-out test split alone has **17 / 44 errors** (fewer than 30), so full categorization covers all **115 / 288 5-fold OOF cross-validation errors** (details in `results/error_analysis.json` and `results/error_analysis.txt`):

| Primary category | Count | Share of OOF errors |
|---|---:|---:|
| `vocab_oov` | 48 | 41.7% |
| `code_mixed_roman` | 22 | 19.1% |
| `negation` | 20 | 17.4% |
| `sarcasm_ambiguous` | 16 | 13.9% |
| `spelling_variant` | 5 | 4.3% |
| `short_text` | 4 | 3.5% |

Most frequent confusions: `negative -> positive` (38), `positive -> negative` (26), and `positive -> neutral` (16).

## Preprocessing & Devanagari Notes

- **Unicode policy (`src/clean.py`)**: NFC normalization, strips invisible formatting characters (ZWSP, ZWNJ, ZWJ, BOM, soft hyphen) so variants like `गर्‍यो` and `गर्यो` collapse to one token, replaces Nepali danda (`।`, `॥`) and punctuation with spaces, and reports script (`devanagari`, `roman`, `mixed`, `other`).
- **Tokenization fix (`src/baseline.py`)**: scikit-learn's default `token_pattern=r"(?u)\b\w\w+\b"` splits Devanagari words at vowel signs (matras) because regex `\w` omits Unicode combining marks. Using `token_pattern=r"\S+"` after cleaning keeps full Nepali words intact.

## Run Locally

```bash
pip install -r requirements.txt

# 1. Create splits, train models, evaluate, and run error analysis
python -m src.data_utils
python -m src.models
python -m src.evaluate
python -m src.error_analysis

# 2. Run tests
pytest -v

# 3. Start the FastAPI demo
uvicorn app.main:app --reload
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "आजको सेवा एकदमै राम्रो र छिटो छ।"}'
```

`POST /predict` returns `label`, `probabilities`, `script`, `script_details`, `model_name`, `latency_ms`, and a `warning` for Roman/code-mixed, empty, or emoji-only inputs.

## Optional GPU Fine-Tuning

`src/finetune_hf.py` provides a ready-to-run Hugging Face fine-tuning script with RTX 2050 4 GB defaults (`xlm-roberta-base`, `batch_size=8`, `grad_accum=2`, `--fp16`). It was **not** run in this environment because the `/` partition only had ~3.3 GB free for model caches.

## Limitations

- **Small prototype dataset (288 sentences)**: useful for reproducible prototyping and honest error analysis, not a production benchmark.
- **Cross-script gap**: OOF macro-F1 drops from **0.6312** on Devanagari to **0.3742** on Roman/code-mixed text; unseen Roman spellings need much larger labeled data or a multilingual transformer.
- **Negation and sarcasm**: TF-IDF features cannot reliably resolve compositional negation (`कुनै गुनासो छैन`) or ironic praise.
