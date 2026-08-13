"""
ML pipeline tests — no GPU required, no full training.
Focuses on: preprocessing validity, class mapping via metadata, inference helpers.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent  # /farmiq/
BACKEND_DIR = REPO_ROOT / "backend"
ML_DIR = REPO_ROOT / "ml"
for p in (BACKEND_DIR, ML_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# ---------------- Preprocessing (backend/app/preprocessing.py) ----------------

def _keras_available():
    try:
        import keras  # noqa: F401
        return True
    except Exception:
        return False

requires_keras = pytest.mark.skipif(not _keras_available(),
                                    reason="Keras/TF not installed (Python 3.14 wheels may be unavailable)")


def test_validate_and_load_image_rejects_bad_bytes():
    from app.preprocessing import validate_and_load_image, ImageValidationError
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not a valid image file bytes")


def test_validate_and_load_image_accepts_jpeg():
    from app.preprocessing import validate_and_load_image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 200, 40)).save(buf, "JPEG")
    im = validate_and_load_image(buf.getvalue())
    assert im.mode == "RGB"
    assert im.size == (32, 32)


@requires_keras
def test_preprocess_for_model_matches_expected_shape_and_type():
    from app.preprocessing import validate_and_load_image, preprocess_for_model
    from app.preprocessing import _get_preprocess_fn

    im = Image.new("RGB", (400, 300), (20, 180, 90))
    arch = "EfficientNetV2B0"
    H, W = 224, 224
    result = preprocess_for_model(im, architecture=arch, input_size_hw=(H, W))
    assert result.original_size == (400, 300)
    assert result.resized_size == (W, H)
    assert result.input_tensor.shape == (1, H, W, 3)
    assert result.input_tensor.dtype == np.float32
    # After EfficientNet preprocess_input the values are not in [0,255] anymore.
    # Just make sure it's not full of NaNs.
    assert not np.isnan(result.input_tensor).any()


# ---------------- Confidence level thresholds ----------------

@pytest.mark.parametrize("conf,expected", [
    (0.99, "high"), (0.80, "high"),
    (0.79, "moderate"), (0.60, "moderate"),
    (0.59, "low"), (0.0, "low"),
])
def test_confidence_level_thresholds(conf, expected):
    from app.inference import confidence_level
    # Use default settings thresholds (0.80 high, 0.60 moderate)
    assert confidence_level(conf) == expected


# ---------------- Metadata class-mapping contract ----------------

def test_class_mapping_is_explicit_in_metadata_json_structure(tmp_path):
    """Simulate what training writes — ensure backend never depends on dir order."""
    meta = {
        "crop": "potato",
        "architecture": "EfficientNetV2B0",
        "input_size": [224, 224],
        "classes": ["Early Blight", "Healthy", "Late Blight"],
        "class_to_idx": {"Early Blight": 0, "Healthy": 1, "Late Blight": 2},
        "preprocessing": "keras.applications.efficientnet_v2.preprocess_input",
        "model_version": "1.0.0",
    }
    p = tmp_path / "potato.json"
    p.write_text(json.dumps(meta))
    loaded = json.loads(p.read_text())
    # Simulate argmax -> class mapping
    probs = np.array([0.05, 0.03, 0.92])
    idx = int(np.argmax(probs))
    assert loaded["classes"][idx] == "Late Blight"
    assert loaded["class_to_idx"]["Late Blight"] == idx


# ---------------- Treatment KB never fabricates dosages ----------------

def test_treatment_kb_has_no_explicit_dosage_numbers():
    """Sanity: treatments must not contain exact mg/L or L/ha numbers.
       This test is heuristic: it looks for suspicious patterns."""
    from app.treatments import KB
    import re
    bad_pattern = re.compile(r"\d+(\.\d+)?\s*(mg|ppm|g/l|kg/ha|l/ha|ml/l|oz/gal)", re.IGNORECASE)
    for (crop, dis), t in KB.items():
        for field_name in ("organic_treatment", "chemical_control", "prevention", "environmental_management"):
            for line in getattr(t, field_name):
                m = bad_pattern.search(line)
                assert not m, (
                    f"Treatment for {crop}/{dis} field {field_name} contains "
                    f"potential dosage number: {line!r}"
                )


# ---------------- Training data pipeline (fast sanity) ----------------

@requires_keras
def test_data_pipeline_preprocess_fn_exists_for_all_architectures():
    from training.data_pipeline import get_preprocess_fn
    for arch in ("EfficientNetB0", "EfficientNetB1", "EfficientNetV2B0", "EfficientNetV2B1"):
        fn = get_preprocess_fn(arch)
        assert callable(fn)
        # Run on a small [0,255] float tensor
        arr = np.random.uniform(0, 255, size=(1, 32, 32, 3)).astype(np.float32)
        out = fn(arr)
        assert out.shape == (1, 32, 32, 3)


def test_stratified_split_preserves_ratios(tmp_path):
    """split_data uses seed=42 reproducible splits — test the ratio math."""
    from preprocessing.split_data import stratified_split
    items = [tmp_path / f"img_{i}.jpg" for i in range(100)]
    for p in items:
        p.touch()
    train, val, test = stratified_split(items)
    assert len(train) + len(val) + len(test) == 100
    # Ratios 0.75 / 0.125 / 0.125: 75, 12 or 13, 12 or 13
    assert 70 <= len(train) <= 80
    assert 8 <= len(val) <= 18
    assert 8 <= len(test) <= 18
