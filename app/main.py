"""FastAPI inference demo for the Nepali sentiment classifier."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.baseline import build_word_char_logreg
from src.clean import clean_text, has_meaningful_text, normalize_unicode, script_stats
from src.data_utils import LABELS, PROJECT_ROOT, get_split_frames, load_dataset
from src.models import MODEL_PATH

app = FastAPI(
    title="Nepali Text Classifier API",
    description="Lightweight 3-class Nepali (Devanagari) sentiment classification demo.",
    version="1.0.0",
)

TMP_MODEL_PATH = Path("/tmp/nepali_sentiment_best_model.joblib")
_MODEL_BUNDLE: Optional[Dict[str, object]] = None


def _train_in_memory() -> Dict[str, object]:
    """Train the lightweight word+char TF-IDF logistic regression model in memory."""
    df = load_dataset()
    train_df, val_df, _ = get_split_frames(df)
    pipeline = build_word_char_logreg()
    pipeline.fit(
        list(train_df["clean_text"]) + list(val_df["clean_text"]),
        list(train_df["label"]) + list(val_df["label"]),
    )
    return {
        "model_name": "word_char_logreg",
        "pipeline": pipeline,
        "labels": list(pipeline.classes_),
    }


def get_model_bundle(model_path: Path = MODEL_PATH) -> Dict[str, object]:
    """Load the saved model bundle, falling back to /tmp or in-memory training."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE
    if model_path.exists():
        _MODEL_BUNDLE = joblib.load(model_path)
        return _MODEL_BUNDLE
    if TMP_MODEL_PATH.exists():
        _MODEL_BUNDLE = joblib.load(TMP_MODEL_PATH)
        return _MODEL_BUNDLE

    bundle = _train_in_memory()
    try:
        TMP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, TMP_MODEL_PATH)
    except OSError:
        pass
    _MODEL_BUNDLE = bundle
    return _MODEL_BUNDLE


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=2000, description="Nepali or Roman-Nepali text")


class PredictResponse(BaseModel):
    label: str
    probabilities: Dict[str, float]
    script: str
    script_details: Dict[str, object]
    model_name: str
    latency_ms: float
    warning: Optional[str] = None


HOME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nepali Text Classifier</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --pos: #22c55e;
      --neu: #eab308;
      --neg: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px 16px;
    }
    .container {
      max-width: 760px;
      margin: 0 auto;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0;
      font-size: 1.65rem;
      font-weight: 700;
    }
    .subtitle {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .nav-links {
      display: flex;
      gap: 10px;
    }
    .nav-links a {
      color: var(--accent);
      text-decoration: none;
      font-size: 0.9rem;
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card);
    }
    .nav-links a:hover {
      border-color: var(--accent);
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    label {
      display: block;
      font-weight: 600;
      margin-bottom: 8px;
    }
    textarea {
      width: 100%;
      min-height: 110px;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 1rem;
      font-family: inherit;
      resize: vertical;
    }
    textarea:focus {
      outline: 2px solid var(--accent);
      border-color: transparent;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 12px 0 16px;
    }
    .sample-btn {
      background: #0f172a;
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.85rem;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .sample-btn:hover {
      color: var(--text);
      border-color: var(--accent);
    }
    .actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .primary-btn {
      background: var(--accent);
      color: #0f172a;
      border: none;
      border-radius: 8px;
      padding: 10px 20px;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
    }
    .primary-btn:hover {
      background: var(--accent-hover);
    }
    .primary-btn:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
    .status-text {
      color: var(--muted);
      font-size: 0.9rem;
    }
    .hidden { display: none; }
    .result-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .badge {
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-weight: 700;
      text-transform: capitalize;
      font-size: 0.95rem;
      color: #0f172a;
    }
    .badge.positive { background: var(--pos); }
    .badge.neutral { background: var(--neu); }
    .badge.negative { background: var(--neg); color: #fff; }
    .meta {
      display: flex;
      gap: 16px;
      font-size: 0.88rem;
      color: var(--muted);
    }
    .meta strong { color: var(--text); }
    .prob-row {
      margin-bottom: 12px;
    }
    .prob-row:last-child { margin-bottom: 0; }
    .prob-label-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      margin-bottom: 4px;
      text-transform: capitalize;
    }
    .bar-track {
      width: 100%;
      height: 10px;
      background: #0f172a;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.25s ease;
    }
    .bar-fill.positive { background: var(--pos); }
    .bar-fill.neutral { background: var(--neu); }
    .bar-fill.negative { background: var(--neg); }
    .warning-box {
      margin-top: 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(234, 179, 8, 0.12);
      border: 1px solid rgba(234, 179, 8, 0.4);
      color: #fde047;
      font-size: 0.88rem;
    }
    .error-box {
      margin-top: 14px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(239, 68, 68, 0.12);
      border: 1px solid rgba(239, 68, 68, 0.4);
      color: #fca5a5;
      font-size: 0.88rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Nepali Text Classifier</h1>
        <p class="subtitle">3-class sentiment analysis for Devanagari &amp; Roman-Nepali text</p>
      </div>
      <nav class="nav-links">
        <a href="/docs">API Docs (/docs)</a>
        <a href="/health">Health (/health)</a>
      </nav>
    </header>

    <section class="card">
      <label for="input-text">Enter Nepali or Roman-Nepali text</label>
      <textarea id="input-text" placeholder="यहाँ नेपाली वा Roman-Nepali वाक्य लेख्नुहोस्..."></textarea>

      <div class="samples" aria-label="Sample sentences">
        <button type="button" class="sample-btn" data-text="आजको सेवा एकदमै राम्रो र छिटो छ, धेरै धन्यवाद!">Positive (Devanagari)</button>
        <button type="button" class="sample-btn" data-text="यो उत्पादन एकदमै खराब रहेछ, समय र पैसा दुवै बर्बाद भयो।">Negative (Devanagari)</button>
        <button type="button" class="sample-btn" data-text="बैठक भोलि बिहान १० बजे कार्यालयमा सुरु हुनेछ।">Neutral (Devanagari)</button>
        <button type="button" class="sample-btn" data-text="Yo service ekdam ramro cha, dhanyabad!">Roman Nepali</button>
      </div>

      <div class="actions">
        <button type="button" id="classify-btn" class="primary-btn">Classify</button>
        <span id="status-text" class="status-text"></span>
      </div>
      <div id="error-box" class="error-box hidden"></div>
    </section>

    <section id="result-card" class="card hidden" aria-live="polite">
      <div class="result-header">
        <div>
          <span style="color: var(--muted); font-size: 0.9rem; margin-right: 8px;">Predicted Label:</span>
          <span id="pred-badge" class="badge"></span>
        </div>
        <div class="meta">
          <span>Script: <strong id="detected-script">-</strong></span>
          <span>Latency: <strong id="latency-ms">-</strong></span>
        </div>
      </div>

      <div id="prob-bars"></div>
      <div id="warning-box" class="warning-box hidden"></div>
    </section>
  </div>

  <script>
    const inputEl = document.getElementById("input-text");
    const classifyBtn = document.getElementById("classify-btn");
    const statusText = document.getElementById("status-text");
    const errorBox = document.getElementById("error-box");
    const resultCard = document.getElementById("result-card");
    const predBadge = document.getElementById("pred-badge");
    const detectedScript = document.getElementById("detected-script");
    const latencyMs = document.getElementById("latency-ms");
    const probBars = document.getElementById("prob-bars");
    const warningBox = document.getElementById("warning-box");

    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        inputEl.value = btn.getAttribute("data-text") || "";
        inputEl.focus();
      });
    });

    async function classify() {
      errorBox.classList.add("hidden");
      classifyBtn.disabled = true;
      statusText.textContent = "Classifying...";

      try {
        const resp = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: inputEl.value }),
        });
        if (!resp.ok) {
          throw new Error(`Request failed with status ${resp.status}`);
        }
        const data = await resp.json();

        predBadge.textContent = data.label;
        predBadge.className = `badge ${data.label}`;
        detectedScript.textContent = data.script;
        latencyMs.textContent = `${data.latency_ms} ms`;

        const order = ["positive", "neutral", "negative"];
        const labels = Object.keys(data.probabilities).sort(
          (a, b) => order.indexOf(a) - order.indexOf(b)
        );
        probBars.innerHTML = labels
          .map((lbl) => {
            const pct = ((data.probabilities[lbl] || 0) * 100).toFixed(1);
            return `
              <div class="prob-row">
                <div class="prob-label-row">
                  <span>${lbl}</span>
                  <span>${pct}%</span>
                </div>
                <div class="bar-track">
                  <div class="bar-fill ${lbl}" style="width: ${pct}%"></div>
                </div>
              </div>
            `;
          })
          .join("");

        if (data.warning) {
          warningBox.textContent = data.warning;
          warningBox.classList.remove("hidden");
        } else {
          warningBox.classList.add("hidden");
        }

        resultCard.classList.remove("hidden");
        statusText.textContent = "";
      } catch (err) {
        statusText.textContent = "";
        errorBox.textContent = err instanceof Error ? err.message : "Classification failed.";
        errorBox.classList.remove("hidden");
      } finally {
        classifyBtn.disabled = false;
      }
    }

    classifyBtn.addEventListener("click", classify);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root() -> HTMLResponse:
    return HTMLResponse(content=HOME_HTML)


@app.get("/health")
def health() -> Dict[str, object]:
    bundle = get_model_bundle()
    return {
        "status": "ok",
        "model_name": bundle["model_name"],
        "labels": list(bundle.get("labels", LABELS)),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if not isinstance(payload.text, str):
        raise HTTPException(status_code=422, detail="text must be a string")

    t0 = time.perf_counter()
    raw_text = normalize_unicode(payload.text)
    s_info = script_stats(raw_text)
    detected = str(s_info["script"])

    bundle = get_model_bundle()
    model_name = str(bundle["model_name"])
    labels = list(bundle["labels"])

    # Handle empty, whitespace-only, punctuation-only, or emoji-only inputs cleanly
    if not raw_text or not has_meaningful_text(raw_text):
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        uniform = round(1.0 / len(labels), 4)
        return PredictResponse(
            label="neutral",
            probabilities={lbl: uniform for lbl in labels},
            script=detected,
            script_details=s_info,
            model_name=model_name,
            latency_ms=latency_ms,
            warning="Input contains no Devanagari, Latin, or numeric characters; returning neutral fallback.",
        )

    cleaned = clean_text(raw_text)
    if not cleaned:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        uniform = round(1.0 / len(labels), 4)
        return PredictResponse(
            label="neutral",
            probabilities={lbl: uniform for lbl in labels},
            script=detected,
            script_details=s_info,
            model_name=model_name,
            latency_ms=latency_ms,
            warning="Input became empty after punctuation normalization; returning neutral fallback.",
        )

    pipeline = bundle["pipeline"]
    raw_probs = pipeline.predict_proba([cleaned])[0]
    probs = {labels[i]: round(float(raw_probs[i]), 4) for i in range(len(labels))}
    pred_label = max(probs, key=probs.get)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    warning = None
    if detected == "roman":
        warning = "Romanized Nepali detected; accuracy is lower than on Devanagari text."
    elif detected == "mixed":
        warning = "Code-mixed Devanagari/Latin text detected; predictions may be less reliable."
    elif detected == "other":
        warning = "No Devanagari or Latin letters detected."

    return PredictResponse(
        label=pred_label,
        probabilities=probs,
        script=detected,
        script_details=s_info,
        model_name=model_name,
        latency_ms=latency_ms,
        warning=warning,
    )
