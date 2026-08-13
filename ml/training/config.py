"""
Training configuration for FarmIQ crop models.

Each crop uses EfficientNetV2B0 as the default baseline because:
  - Good accuracy / model-size ratio
  - Fast inference even on CPU for deployment
  - Standard ImageNet preprocessing matches the pretrained weights

If a specific crop performs poorly, we can upgrade to EfficientNetV2B1
per-crop by editing CROP_MODEL_OVERRIDES below.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Fixed global settings ---
RANDOM_SEED = 42
DEFAULT_INPUT_SIZE = (224, 224)  # (height, width)
DEFAULT_ARCHITECTURE = "EfficientNetV2B0"
# Ratios already applied during split. We read splits directly from split CSVs.

# Per-crop architecture override: {crop_name: architecture_name}
# Allowed: EfficientNetB0, EfficientNetB1, EfficientNetV2B0, EfficientNetV2B1
CROP_MODEL_OVERRIDES: Dict[str, str] = {
    # Example: "rice": "EfficientNetV2B1",
}

# --- Transfer learning hyperparameters (Stage 1 + Stage 2) ---
@dataclass
class TrainConfig:
    # Architecture
    architecture: str = DEFAULT_ARCHITECTURE
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE

    # Stage 1: frozen backbone, train head only
    stage1_epochs: int = 15
    stage1_batch_size: int = 32
    stage1_lr: float = 1e-3
    stage1_dropout: float = 0.3

    # Stage 2: fine-tune upper layers of backbone
    stage2_enabled: bool = True
    stage2_epochs: int = 25
    stage2_batch_size: int = 16
    stage2_lr: float = 1e-5
    stage2_unfreeze_from: int = 20  # unfreeze last N layers (blocks) of backbone
    stage2_dropout: float = 0.3

    # Callbacks
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5

    # Augmentation
    augment_rotation_range: int = 20
    augment_width_shift: float = 0.15
    augment_height_shift: float = 0.15
    augment_zoom_range: float = 0.15
    augment_horizontal_flip: bool = True
    augment_vertical_flip: bool = False
    augment_brightness: tuple[float, float] = (0.8, 1.2)

    # Class weights
    use_class_weights: bool = True

    # Output paths
    saved_models_dir: Path = REPO_ROOT / "backend" / "saved_models"
    model_metadata_dir: Path = REPO_ROOT / "backend" / "model_metadata"
    evaluation_dir: Path = REPO_ROOT / "ml" / "evaluation"

    # HuggingFace Hub model storage (optional — if you want to push trained models)
    hf_repo_id: Optional[str] = None  # e.g., "your-username/farmiq-models"


def config_for_crop(crop: str) -> TrainConfig:
    cfg = TrainConfig()
    cfg.architecture = CROP_MODEL_OVERRIDES.get(crop, DEFAULT_ARCHITECTURE)
    cfg.saved_models_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_metadata_dir.mkdir(parents=True, exist_ok=True)
    (cfg.evaluation_dir / "reports").mkdir(parents=True, exist_ok=True)
    (cfg.evaluation_dir / "figures").mkdir(parents=True, exist_ok=True)
    return cfg
