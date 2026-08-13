"""
Backend API tests — run with `pytest tests/` from the `farmiq/` directory.

Tests use the FastAPI TestClient and do NOT require a running server.
They do NOT require real Keras models; we mock the inference path where needed.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent  # /farmiq/
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from app.main import create_app
    return TestClient(create_app())


# --------------------- helpers ---------------------

def make_dummy_jpeg_bytes(size=(256, 256), color=(120, 180, 60)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# --------------------- / and /health ---------------------

def test_root_returns_metadata(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "FarmIQ" in body["name"]
    assert body["health_endpoint"].endswith("/health")
    assert body["predict_endpoint"].endswith("/predict")


def test_health_includes_models_and_weather_flags(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body.keys()) >= {"models_available", "models_missing", "weather_available", "version"}


# --------------------- /crops ---------------------

def test_crops_endpoint_lists_four_crops(client):
    r = client.get("/crops")
    assert r.status_code == 200
    body = r.json()
    assert sorted(body["supported_crops"]) == ["pepper", "potato", "rice", "tomato"]
    for crop in body["supported_crops"]:
        assert crop in body["crops"]


# --------------------- /predict validation ---------------------

def test_predict_requires_image_file(client):
    r = client.post("/predict", data={"crop_type": "potato"})
    assert r.status_code in (400, 422)


def test_predict_requires_valid_crop(client):
    jpg = make_dummy_jpeg_bytes()
    r = client.post(
        "/predict",
        files={"image": ("leaf.jpg", jpg, "image/jpeg")},
        data={"crop_type": "banana"},
    )
    assert r.status_code == 422
    body = r.json()
    assert "banana" in str(body.get("detail", "")).lower() or (
        isinstance(body.get("detail"), dict) and "supported" in body["detail"]
    )


def test_predict_rejects_empty_image(client):
    r = client.post(
        "/predict",
        files={"image": ("leaf.jpg", b"", "image/jpeg")},
        data={"crop_type": "potato"},
    )
    assert r.status_code == 422


def test_predict_rejects_invalid_image_bytes(client):
    r = client.post(
        "/predict",
        files={"image": ("leaf.jpg", b"this is not a jpeg", "image/jpeg")},
        data={"crop_type": "potato"},
    )
    assert r.status_code == 422
    assert "invalid" in (r.json().get("detail") or "").lower()


# --------------------- /treatments ---------------------

def test_treatments_returns_treatment_for_known_crop_disease(client):
    r = client.get("/treatments/potato/late%20blight")
    assert r.status_code == 200
    body = r.json()
    assert body["disease"].lower() == "late blight"
    assert body["crop"] == "potato"
    for key in ("organic_treatment", "chemical_control", "prevention", "environmental_management"):
        assert isinstance(body[key], list)
    assert "disclaimer" in body and body["disclaimer"]


def test_treatments_returns_generic_for_unknown_disease(client):
    r = client.get("/treatments/rice/imaginary_disease_x")
    assert r.status_code == 200
    body = r.json()
    assert body["disease"] == "imaginary_disease_x"
    assert len(body["organic_treatment"]) >= 1  # generic fallback populated


# --------------------- Mocked inference /predict ---------------------

def test_predict_with_mocked_model_returns_full_response(client, monkeypatch):
    """If a model is not present on disk, the inference path fails with 503 ModelUnavailable.
       This test patches `predict_from_image_bytes` in BOTH inference and main modules,
       simulates a real prediction flow, and verifies the response schema is fully populated."""
    from app import inference
    import app.main as main_mod

    def fake(*a, **kw):
        return inference.PredictionRawResult(
            crop="potato",
            predicted_class="Late Blight",
            confidence=0.9423,
            confidence_level="high",
            class_probabilities={"Early Blight": 0.05, "Late Blight": 0.9423, "Healthy": 0.0077},
            model_used="EfficientNetV2B0",
            inference_ms=182,
        )

    # main.py imports the NAME at module load, so patch there too
    monkeypatch.setattr(inference, "predict_from_image_bytes", fake)
    monkeypatch.setattr(main_mod, "predict_from_image_bytes", fake)

    jpg = make_dummy_jpeg_bytes()
    # No location provided -> weather unavailable but prediction succeeds
    r = client.post(
        "/predict",
        files={"image": ("leaf.jpg", jpg, "image/jpeg")},
        data={"crop_type": "potato"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["crop_type"] == "potato"
    assert body["predicted_class"] == "Late Blight"
    assert abs(body["confidence"] - 0.9423) < 1e-4
    assert body["confidence_level"] == "high"
    assert body["model_used"] == "EfficientNetV2B0"
    assert body["inference_ms"] == 182
    assert isinstance(body["all_probabilities"], dict)
    # Treatment is present
    t = body["treatment"]
    assert t["disease"].lower() == "late blight" and t["crop"] == "potato"
    assert len(t["prevention"]) > 0
    # Weather unavailable but not failed
    assert body["weather"]["available"] is False
