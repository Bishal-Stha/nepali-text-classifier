"""FastAPI inference demo for the Nepali sentiment classifier."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import joblib
from fastapi import FastAPI, HTTPException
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


@app.get("/")
def root() -> Dict[str, object]:
    return {
        "service": "Nepali Text Classifier API",
        "status": "ok",
        "endpoints": ["/health", "/predict", "/docs"],
    }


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
