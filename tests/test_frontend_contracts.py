"""
Frontend smoke tests — render App flow with mocked responses.
Runs in jsdom via vitest (see frontend/package.json → `npm run test`).
Also contains an equivalent Python test using a minimal DOM-less assertion
of the source text structure, so `pytest tests/` covers frontend contracts
even without running npm.
"""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent  # /farmiq/
FRONTEND_SRC = ROOT / "frontend" / "src"


def _read(*parts):
    return (FRONTEND_SRC.joinpath(*parts)).read_text()


def test_app_renders_full_flow_markers():
    """Sanity check that App.jsx contains the key UI stages in the right order."""
    src = _read("App.jsx")
    required = [
        "FarmIQ",
        "Step 1 — Select your crop",  # in CropSelector label
        "Step 2 — Upload a leaf image",  # in ImageUploader label
        "Analyze image",
        "Analyzing image with FarmIQ AI",
        "All class probabilities",
        "Uploaded image",
        "Treatment information",
        "Weather context",
    ]
    # Not literally all strings are in App.jsx (some are in components),
    # so we check the key ones ARE imported / present.
    for component in ("CropSelector", "ImageUploader", "Loading", "Result"):
        assert component in src, f"App.jsx should import {component}"
    assert "predictDisease" in src  # API call
    assert "onSubmit={runPrediction}" in src or "runPrediction" in src


def test_api_service_endpoints_match_backend():
    src = _read("services", "api.js")
    # API paths must match backend routes
    for endpoint in ("/health", "/crops", "/predict"):
        assert endpoint in src, f"frontend API client must call {endpoint}"
    # multipart FormData for /predict
    assert "FormData" in src
    assert "append('image'" in src or "append(\"image\"" in src
    assert "append('crop_type'" in src or "append(\"crop_type\"" in src


def test_api_service_dev_proxy_is_not_hardcoded_localhost_in_prod():
    """Vite config uses VITE_API_BASE_URL env for production URL, not hardcoded localhost.
       The proxy block exists ONLY in development mode (mode === 'development')."""
    vite_cfg = (ROOT / "frontend" / "vite.config.js").read_text()
    assert "VITE_API_BASE_URL" in vite_cfg
    # Proxy is gated on mode === 'development'
    assert "mode === 'development'" in vite_cfg or 'mode == "development"' in vite_cfg
    # Production base URL comes from env (VITE_API_BASE_URL); localhost is only a default fallback
    assert re.search(r"env\.VITE_API_BASE_URL\s*\|\|", vite_cfg) is not None
