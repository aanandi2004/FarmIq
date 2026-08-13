"""
Train a single crop-specific crop disease classifier.

Usage:
  python -m ml.training.train_model --crop potato
  python -m ml.training.train_model --crop tomato --epochs 40
  python -m ml.training.train_model --crop all   (same as train_all.py)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.training.config import TrainConfig, config_for_crop, RANDOM_SEED
from ml.training.data_pipeline import (
    build_train_augmentation_layer,
    compute_class_weights,
    get_preprocess_fn,
    list_classes_from_split,
    load_image_dataset,
)
from ml.training.model_builder import (
    build_model,
    compile_stage1,
    compile_stage2,
    make_callbacks,
)
from ml.evaluation.evaluate import evaluate_model


def set_seeds(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


def _classes_for_crop(crop: str) -> List[str]:
    splits_dir = REPO_ROOT / "ml" / "data" / "splits" / crop
    if not splits_dir.exists():
        raise FileNotFoundError(
            f"Splits directory missing for crop '{crop}': {splits_dir}\n"
            f"Run: python -m ml.preprocessing.download_datasets\n"
            f"then: python -m ml.preprocessing.clean_data\n"
            f"then: python -m ml.preprocessing.split_data"
        )
    classes = list_classes_from_split([
        splits_dir / "train.csv", splits_dir / "val.csv", splits_dir / "test.csv"
    ])
    if not classes:
        raise FileNotFoundError(f"No classes found for crop '{crop}'. Check split CSVs.")
    return classes


def train_single_crop(crop: str, config: TrainConfig | None = None) -> Dict:
    """Train one crop model end-to-end (Stage 1 + Stage 2 + Eval). Returns result dict."""
    set_seeds(RANDOM_SEED)
    if config is None:
        config = config_for_crop(crop)

    splits_dir = REPO_ROOT / "ml" / "data" / "splits" / crop
    classes = _classes_for_crop(crop)
    n_classes = len(classes)
    print(f"\n{'=' * 60}")
    print(f" TRAINING CROP: {crop.upper()}")
    print(f" Architecture:  {config.architecture}")
    print(f" Input size:    {config.input_size}")
    print(f" Classes ({n_classes}): {classes}")
    print(f"{'=' * 60}")

    preprocess_fn = get_preprocess_fn(config.architecture)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # --- Build datasets ---
    aug_layer = build_train_augmentation_layer(
        rotation_range=config.augment_rotation_range,
        width_shift=config.augment_width_shift,
        height_shift=config.augment_height_shift,
        zoom_range=config.augment_zoom_range,
        horizontal_flip=config.augment_horizontal_flip,
        vertical_flip=config.augment_vertical_flip,
        brightness=config.augment_brightness,
    )

    print("[data] Building train dataset...")
    train_ds, n_train = load_image_dataset(
        split_csv=splits_dir / "train.csv",
        classes=classes,
        image_size=config.input_size,
        batch_size=config.stage1_batch_size,
        shuffle=True,
        preprocess_fn=preprocess_fn,
        augmentation_layer=aug_layer,
    )
    print(f"       train samples: {n_train}")

    print("[data] Building val dataset...")
    val_ds, n_val = load_image_dataset(
        split_csv=splits_dir / "val.csv",
        classes=classes,
        image_size=config.input_size,
        batch_size=config.stage1_batch_size,
        shuffle=False,
        preprocess_fn=preprocess_fn,
        augmentation_layer=None,
    )
    print(f"       val samples: {n_val}")

    class_weights = None
    if config.use_class_weights:
        class_weights = compute_class_weights(splits_dir / "train.csv", class_to_idx)
        if class_weights:
            print(f"[data] Class weights: {class_weights}")

    # --- Run directory ---
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPO_ROOT / "ml" / "training" / "runs" / f"{crop}_{config.architecture}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] Output directory: {run_dir}")

    # ==================== Stage 1: train head ====================
    print("\n--- Stage 1: Train classification head (backbone frozen) ---")
    model = build_model(
        architecture=config.architecture,
        input_size=config.input_size,
        n_classes=n_classes,
        dropout=config.stage1_dropout,
        include_backbone=True,
        trainable_backbone_layers=0,
    )
    compile_stage1(model, lr=config.stage1_lr)

    callbacks_s1, best_s1_ckpt = make_callbacks(
        run_dir, stage="stage1",
        patience=config.early_stopping_patience,
        reduce_lr_patience=config.reduce_lr_patience,
        reduce_lr_factor=config.reduce_lr_factor,
    )

    t0 = time.time()
    history_s1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.stage1_epochs,
        callbacks=callbacks_s1,
        class_weight=class_weights,
        verbose=1,
    )
    print(f"Stage 1 complete in {time.time() - t0:.1f}s")

    # Reload best stage1 weights (restore_best_weights already does this, but be explicit)
    if best_s1_ckpt.exists():
        model.load_weights(str(best_s1_ckpt))

    # Save stage1 history
    (run_dir / "stage1_history.json").write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history_s1.history.items()}, indent=2)
    )

    # ==================== Stage 2: fine tune ====================
    if config.stage2_enabled:
        print("\n--- Stage 2: Fine-tune upper backbone layers ---")
        # Rebuild with partial unfreeze + restore head weights from stage1
        # To preserve stage1 head weights, first save full weights, rebuild, then load.
        stage1_full = run_dir / "stage1" / "full_weights_stage1.weights.h5"
        stage1_full.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(stage1_full))

        model = build_model(
            architecture=config.architecture,
            input_size=config.input_size,
            n_classes=n_classes,
            dropout=config.stage2_dropout,
            include_backbone=True,
            trainable_backbone_layers=config.stage2_unfreeze_from,
        )
        model.load_weights(str(stage1_full))
        compile_stage2(model, lr=config.stage2_lr)

        # Rebuild train/val with stage2 batch size (typically smaller)
        train_ds2, _ = load_image_dataset(
            split_csv=splits_dir / "train.csv", classes=classes,
            image_size=config.input_size, batch_size=config.stage2_batch_size,
            shuffle=True, preprocess_fn=preprocess_fn, augmentation_layer=aug_layer,
        )
        val_ds2, _ = load_image_dataset(
            split_csv=splits_dir / "val.csv", classes=classes,
            image_size=config.input_size, batch_size=config.stage2_batch_size,
            shuffle=False, preprocess_fn=preprocess_fn, augmentation_layer=None,
        )

        callbacks_s2, best_s2_ckpt = make_callbacks(
            run_dir, stage="stage2",
            patience=config.early_stopping_patience,
            reduce_lr_patience=config.reduce_lr_patience,
            reduce_lr_factor=config.reduce_lr_factor,
        )

        t0 = time.time()
        history_s2 = model.fit(
            train_ds2,
            validation_data=val_ds2,
            epochs=config.stage2_epochs,
            callbacks=callbacks_s2,
            class_weight=class_weights,
            verbose=1,
        )
        print(f"Stage 2 complete in {time.time() - t0:.1f}s")
        if best_s2_ckpt.exists():
            model.load_weights(str(best_s2_ckpt))

        (run_dir / "stage2_history.json").write_text(
            json.dumps({k: [float(v) for v in vals] for k, vals in history_s2.history.items()}, indent=2)
        )
    else:
        print("[info] Stage 2 disabled via config.")

    # ==================== Export final model + metadata ====================
    print("\n--- Exporting final model ---")
    saved_models_dir = config.saved_models_dir
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    final_model_path = saved_models_dir / f"{crop}.keras"
    model.save(str(final_model_path))
    final_size_mb = final_model_path.stat().st_size / (1024 * 1024)
    print(f"  Saved model -> {final_model_path}  ({final_size_mb:.1f} MB)")

    metadata = {
        "crop": crop,
        "architecture": config.architecture,
        "input_size": list(config.input_size),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "preprocessing": f"keras.applications.{_arch_preprocess_module(config.architecture)}.preprocess_input",
        "normalization_note": "images resized to HxW, scaled to [0,255] float, then passed through the keras.applications preprocess_input for the architecture.",
        "model_version": "1.0.0",
        "trained_at": datetime.now().isoformat(),
        "train_samples": n_train,
        "val_samples": n_val,
        "model_size_mb": round(final_size_mb, 2),
        "training_seed": RANDOM_SEED,
    }
    metadata_path = config.model_metadata_dir / f"{crop}.json"
    config.model_metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"  Saved metadata -> {metadata_path}")

    # ==================== Evaluate on test set ====================
    print("\n--- Evaluating on TEST set ---")
    eval_result = evaluate_model(
        crop=crop,
        model_path=final_model_path,
        metadata=metadata,
        config=config,
        run_dir=run_dir,
        class_names=classes,
    )

    result = {
        "crop": crop,
        "architecture": config.architecture,
        "model_path": str(final_model_path),
        "metadata_path": str(metadata_path),
        "run_dir": str(run_dir),
        "classes": classes,
        "model_size_mb": round(final_size_mb, 2),
        "evaluation": eval_result,
    }
    (run_dir / "training_result.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"\n[done] {crop.upper()} — test accuracy = {eval_result.get('accuracy', -1):.4f}")
    return result


def _arch_preprocess_module(arch: str) -> str:
    if arch.startswith("EfficientNetV2"):
        return "efficientnet_v2"
    return "efficientnet"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a FarmIQ crop model")
    parser.add_argument("--crop", required=True,
                        choices=["potato", "tomato", "pepper", "rice", "all"],
                        help="Crop to train, or 'all' to train all four sequentially.")
    args = parser.parse_args()

    if args.crop == "all":
        from ml.train_all import train_all_crops
        train_all_crops()
        return

    train_single_crop(args.crop)


if __name__ == "__main__":
    main()
