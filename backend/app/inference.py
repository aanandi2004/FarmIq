"""
Model loading and inference engine for FarmIQ backend.

Responsibilities:
  - Load crop-specific model (.keras) + metadata (.json) on first use.
  - Cache loaded Keras models in memory per process so we don't re-load on every request.
  - Run preprocessing + model inference on a validated PIL image.
  - Map softmax probabilities to class names via metadata.classes (never from directory order).
  - Compute confidence level (high / moderate / low) from config thresholds.
  - Emit structured logs for observability (no user data).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from .config import get_settings
from .preprocessing import (
    ImageValidationError,
    preprocess_for_model,
    validate_and_load_image,
)

logger = logging.getLogger(__name__)


# In-memory cache — one Keras model per crop. This is intentionally process-local;
# under a multi-worker server (gunicorn/uvicorn workers), each worker has its own copy,
# which is fine — the alternative is a per-request load which is 10-100x slower.
@dataclass
class LoadedModel:
    model: object  # keras.Model
    metadata: Dict
    loaded_at: float


_MODEL_CACHE: Dict[str, LoadedModel] = {}
_LOCK = threading.Lock()


class ModelUnavailableError(RuntimeError):
    """Raised when a model/metadata for the requested crop is missing."""
    pass


def confidence_level(confidence: float) -> str:
    s = get_settings()
    if confidence >= s.confidence_high:
        return "high"
    if confidence >= s.confidence_moderate:
        return "moderate"
    return "low"


def _model_and_metadata_paths(crop: str) -> Tuple[Path, Path]:
    s = get_settings()
    crop_l = crop.strip().lower()
    return (s.saved_models_dir / f"{crop_l}.keras",
            s.model_metadata_dir / f"{crop_l}.json")


def _ensure_models_locally(crop: str) -> None:
    """If models are missing and HF repo ID is set, try to download them."""
    s = get_settings()
    model_path, meta_path = _model_and_metadata_paths(crop)
    if model_path.exists() and meta_path.exists():
        return
    if not s.hf_model_repo_id:
        return
    try:
        from .model_storage import ensure_all_models
    except ImportError as ex:
        logger.warning("model_storage missing; cannot auto-download crop %s: %s", crop, ex)
        return
    try:
        ensure_all_models(
            repo_id=s.hf_model_repo_id,
            token=s.hf_token,
            supported_crops=[crop.strip().lower()],
            saved_models_dir=s.saved_models_dir,
            model_metadata_dir=s.model_metadata_dir,
        )
    except Exception as ex:
        logger.warning("ensure_all_models failed for %s: %s", crop, ex)


def _load_keras_model_safely(path: Path):
    """Load a .keras model, raising ModelUnavailableError on failure."""
    try:
        import tensorflow as tf  # import here so import of this module is fast when TF is missing
        return tf.keras.models.load_model(str(path), compile=False)
    except Exception as ex:
        logger.exception("Failed to load Keras model %s", path)
        raise ModelUnavailableError(f"Failed to load model '{path.name}': {ex}") from ex


def load_model_for_crop(crop: str, force_reload: bool = False) -> LoadedModel:
    """Load & cache the Keras model + metadata JSON for a crop."""
    crop_l = crop.strip().lower()
    s = get_settings()
    if crop_l not in s.supported_crops:
        raise ValueError(f"Unsupported crop '{crop}'. Supported: {s.supported_crops}")

    if crop_l in _MODEL_CACHE and not force_reload:
        return _MODEL_CACHE[crop_l]

    with _LOCK:
        if crop_l in _MODEL_CACHE and not force_reload:
            return _MODEL_CACHE[crop_l]

        # Try HF Hub download if local files missing
        _ensure_models_locally(crop_l)

        model_path, meta_path = _model_and_metadata_paths(crop_l)
        if not model_path.exists():
            raise ModelUnavailableError(
                f"Model file not found: {model_path}. Train the model first "
                f"(python -m ml.training.train_model --crop {crop_l}) or configure "
                f"HF_MODEL_REPO_ID to auto-download."
            )
        if not meta_path.exists():
            raise ModelUnavailableError(f"Model metadata not found: {meta_path}")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        model = _load_keras_model_safely(model_path)

        loaded = LoadedModel(model=model, metadata=metadata, loaded_at=time.time())
        _MODEL_CACHE[crop_l] = loaded

        logger.info(
            "MODEL LOADED crop=%s architecture=%s version=%s classes=%d input=%s size_MB=%.1f",
            crop_l,
            metadata.get("architecture"),
            metadata.get("model_version"),
            len(metadata.get("classes", [])),
            metadata.get("input_size"),
            metadata.get("model_size_mb", 0),
        )
        return loaded


def available_crops_on_disk() -> Tuple[list[str], list[str]]:
    """Return (available_crops, missing_crops) based on model+metadata file existence."""
    s = get_settings()
    ok, missing = [], []
    for crop in s.supported_crops:
        mp, meta = _model_and_metadata_paths(crop)
        if mp.exists() and meta.exists():
            ok.append(crop)
        else:
            missing.append(crop)
    return ok, missing


@dataclass
class PredictionRawResult:
    crop: str
    predicted_class: str
    confidence: float
    confidence_level: str
    class_probabilities: Dict[str, float]
    model_used: str
    inference_ms: int


def predict_from_image_bytes(
    image_bytes: bytes,
    crop: str,
) -> PredictionRawResult:
    """
    End-to-end inference pipeline:
      1. Validate + load image bytes into PIL RGB.
      2. Load cached model + metadata for crop.
      3. Apply exact training preprocessing.
      4. Run model.predict.
      5. Map probabilities to class names via metadata.classes.
      6. Compute confidence level.

    Raises:
      ValueError / ImageValidationError — bad input
      ModelUnavailableError — missing model
    """
    t0 = time.perf_counter()
    pil_image = validate_and_load_image(image_bytes)
    loaded = load_model_for_crop(crop)
    arch = loaded.metadata["architecture"]
    H, W = loaded.metadata["input_size"]
    classes: list[str] = loaded.metadata["classes"]
    if not classes:
        raise ModelUnavailableError(f"Metadata for crop '{crop}' has empty classes list.")

    pp = preprocess_for_model(pil_image, architecture=arch, input_size_hw=(H, W))
    probs = loaded.model(pp.input_tensor, training=False).numpy()

    if probs.ndim == 2 and probs.shape[0] == 1:
        probs_vec = probs[0]
    else:
        probs_vec = np.squeeze(probs)
    # Guard against length mismatch
    if len(probs_vec) != len(classes):
        raise ModelUnavailableError(
            f"Model output dim {len(probs_vec)} != metadata classes len {len(classes)}."
        )

    idx = int(np.argmax(probs_vec))
    predicted_class = classes[idx]
    confidence = float(probs_vec[idx])
    class_probs = {classes[i]: float(probs_vec[i]) for i in range(len(classes))}

    return PredictionRawResult(
        crop=crop.strip().lower(),
        predicted_class=predicted_class,
        confidence=confidence,
        confidence_level=confidence_level(confidence),
        class_probabilities=class_probs,
        model_used=arch,
        inference_ms=int((time.perf_counter() - t0) * 1000),
    )
