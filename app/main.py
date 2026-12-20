"""FastAPI inference demo for the Nepali sentiment classifier."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.clean import clean_text, has_meaningful_text, normalize_unicode, script_stats
from src.data_utils import LABELS, PROJECT_ROOT
from src.models import MODEL_PATH, train_and_save_best

app = FastAPI(
    title="Nepali Text Classifier API",
    description="Lightweight 3-class Nepali (Devanagari) sentiment classification demo.",
    version="1.0.0",
)

_MODEL_BUNDLE: Optional[Dict[str, object]] = None


def get_model_bundle(model_path: Path = MODEL_PATH) -> Dict[str, object]:
    """Load the saved model bundle (or train locally if missing)."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE
    if not model_path.exists():
        train_and_save_best(output_path=model_path)
    _MODEL_BUNDLE = joblib.load(model_path)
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
