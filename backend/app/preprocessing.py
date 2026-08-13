"""
Image preprocessing for the FarmIQ inference API.

IMPORTANT: This module MUST mirror the preprocessing applied during training
in `ml/training/data_pipeline.py`. Any mismatch here causes train-deploy drift
and silently bad predictions.

The contract (from metadata JSON):
  - input_size = [H, W]
  - preprocessing = "keras.applications.<module>.preprocess_input"
  - images are loaded as RGB JPEG, resized to HxW with bilinear interpolation,
    scaled to the [0, 255] float range, then passed through the architecture's
    official preprocess_input function.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 80_000_000  # safety upper bound (~8944x8944)


class ImageValidationError(ValueError):
    """Raised when the uploaded image is invalid, corrupted, or oversized."""
    pass


@dataclass
class PreprocessResult:
    input_tensor: np.ndarray  # shape (1, H, W, 3), float32, already preprocessed
    original_size: Tuple[int, int]  # (W, H)
    resized_size: Tuple[int, int]  # (W, H)


def validate_and_load_image(data: Union[bytes, bytearray, io.BufferedIOBase, Path, str]) -> Image.Image:
    """
    Load bytes/file/path into a PIL RGB Image. Validate format, size, and readability.

    Raises ImageValidationError on any problem.
    """
    try:
        if isinstance(data, (bytes, bytearray)):
            src = io.BytesIO(bytes(data))
        elif isinstance(data, io.BufferedIOBase):
            src = data
        elif isinstance(data, (Path, str)):
            src = open(data, "rb")
        else:
            raise ImageValidationError("Unsupported image source type.")

        with Image.open(src) as im:
            fmt = im.format
            if fmt is None or fmt.upper() not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt}'. Allowed: {sorted(ALLOWED_FORMATS)}."
                )
            im.load()
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if w * h > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    f"Image too large: {w}x{h} pixels exceeds {MAX_IMAGE_PIXELS} px limit."
                )
            if im.mode != "RGB":
                im = im.convert("RGB")
            return im.copy()
    except ImageValidationError:
        raise
    except Exception as ex:
        logger.info("Image validation failed: %s", ex)
        raise ImageValidationError(f"Invalid or corrupted image: {ex}") from ex


def _get_preprocess_fn(architecture: str):
    """Return the keras.applications preprocess_input function for the arch."""
    mapping = {
        "EfficientNetB0": "keras.applications.efficientnet",
        "EfficientNetB1": "keras.applications.efficientnet",
        "EfficientNetV2B0": "keras.applications.efficientnet_v2",
        "EfficientNetV2B1": "keras.applications.efficientnet_v2",
    }
    if architecture not in mapping:
        raise ValueError(f"Unknown architecture '{architecture}'. Cannot get preprocess function.")
    import importlib
    mod = importlib.import_module(mapping[architecture])
    return mod.preprocess_input


def preprocess_for_model(
    image: Image.Image,
    architecture: str,
    input_size_hw: Tuple[int, int],
) -> PreprocessResult:
    """
    Apply the exact same preprocessing used during training.

    TRAINING-DEPLOY CONTRACT (mirrors ml.training.data_pipeline._preprocess_effnet):
      1. Resize bilinearly to (W, H)  [matches tf.image.resize default bilinear]
      2. uint8 -> float32 [0, 255]
      3. EfficientNetV2:  pixels / 127.5  - 1.0   → range [-1, +1]
         EfficientNet B0/B1: imagenet torch-style (x/255 − mean) / std  → this function falls back
         to calling the actual keras.applications.preprocess_input to guarantee exact parity.

    Parameters
    ----------
    image : PIL Image (RGB) from validate_and_load_image
    architecture : str — one of the EfficientNet variants
    input_size_hw : (H, W) — from metadata['input_size']

    Returns
    -------
    PreprocessResult — input_tensor is ready to be fed to the model.
    """
    original_w, original_h = image.size
    H, W = input_size_hw

    # Resize using bilinear (matches tf.image.resize default behavior used in training data pipeline)
    resized = image.resize((W, H), resample=Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    # For EfficientNetV2 we inline the simple /127.5 - 1.0 so the backend does NOT depend
    # on importing tf/keras at runtime (important for deployment container size). It is
    # numerically identical to keras.applications.efficientnet_v2.preprocess_input.
    if architecture.startswith("EfficientNetV2"):
        preprocessed = arr / 127.5 - 1.0
    else:
        preprocess_fn = _get_preprocess_fn(architecture)
        preprocessed = preprocess_fn(arr)

    if preprocessed.dtype != np.float32:
        preprocessed = preprocessed.astype(np.float32, copy=False)

    # Add batch dim
    tensor = np.expand_dims(preprocessed, axis=0)
    return PreprocessResult(
        input_tensor=tensor,
        original_size=(original_w, original_h),
        resized_size=(W, H),
    )
