"""Tests for the FastAPI inference service."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_serves_html_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Nepali Text Classifier" in resp.text
    assert 'fetch("/predict"' in resp.text


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert set(data["labels"]) == {"negative", "neutral", "positive"}
    assert "model_name" in data


def test_predict_devanagari_valid_schema():
    resp = client.post("/predict", json={"text": "आजको सेवा एकदमै राम्रो र छिटो छ।"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] in {"negative", "neutral", "positive"}
    assert data["script"] == "devanagari"
    assert isinstance(data["latency_ms"], float) and data["latency_ms"] >= 0.0
    assert set(data["probabilities"].keys()) == {"negative", "neutral", "positive"}
    assert abs(sum(data["probabilities"].values()) - 1.0) < 0.02
    assert data["warning"] is None


def test_predict_roman_nepali_flags_warning():
    resp = client.post("/predict", json={"text": "Yo service ekdam ramro cha, dhanyabad!"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["script"] == "roman"
    assert data["warning"] is not None
    assert "Romanized" in data["warning"]


def test_predict_empty_and_emoji_only_edge_cases():
    for sample in ("", "   ", "😂😂🔥", "।॥!!!"):
        resp = client.post("/predict", json={"text": sample})
        assert resp.status_code == 200
        data = resp.json()
        assert data["label"] == "neutral"
        assert data["script"] == "other"
        assert data["warning"] is not None


def test_predict_invalid_payload_returns_422():
    resp_missing = client.post("/predict", json={})
    assert resp_missing.status_code == 422

    resp_wrong_type = client.post("/predict", json={"text": ["not", "a", "string"]})
    assert resp_wrong_type.status_code == 422
