"""
Model factory for FarmIQ — builds EfficientNet/EfficientNetV2 classifiers with
transfer learning + a classification head tailored to each crop's class count.

Training is performed in two stages:
  Stage 1: freeze backbone, train only the classification head.
  Stage 2: unfreeze upper N layers of the backbone, fine-tune with low LR.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from .config import TrainConfig


def build_model(
    architecture: str,
    input_size: Tuple[int, int],
    n_classes: int,
    dropout: float,
    include_backbone: bool = True,
    trainable_backbone_layers: int = 0,
):
    """
    Build a Keras classification model.

    Parameters
    ----------
    architecture : str
        One of: EfficientNetB0, EfficientNetB1, EfficientNetV2B0, EfficientNetV2B1
    input_size : (H, W)
    n_classes : int
    dropout : float
    include_backbone : bool
        If False, only return the classification head (used only for testing).
    trainable_backbone_layers : int
        Number of LAST backbone layers to leave trainable (0 = freeze all).
    """
    from tensorflow import keras
    from .data_pipeline import get_application_modules

    app_mod, cls_name, _ = get_application_modules(architecture)
    backbone_cls = getattr(app_mod, cls_name)

    input_shape = (input_size[0], input_size[1], 3)
    inputs = keras.Input(shape=input_shape, name="input_image")

    if not include_backbone:
        x = keras.layers.GlobalAveragePooling2D(name="gap")(inputs)
        x = keras.layers.Dropout(dropout, name="head_dropout")(x)
        outputs = keras.layers.Dense(n_classes, activation="softmax", name="predictions")(x)
        return keras.Model(inputs=inputs, outputs=outputs, name=f"{architecture}_head_only")

    # EfficientNet expects preprocessed inputs; preprocessing is done in the
    # tf.data pipeline (and mirrored in the backend inference preprocessing).
    backbone = backbone_cls(
        include_top=False,
        weights="imagenet",
        input_tensor=None,
        input_shape=input_shape,
        pooling=None,
        classes=n_classes,
        include_preprocessing=False,
    )

    # Freeze or partially unfreeze backbone
    if trainable_backbone_layers == 0:
        backbone.trainable = False
    else:
        backbone.trainable = True
        # Freeze all but the last `trainable_backbone_layers` trainable layers.
        total_trainable = len([l for l in backbone.layers if hasattr(l, "trainable")])
        cutoff = max(0, total_trainable - trainable_backbone_layers)
        count = 0
        for layer in backbone.layers:
            if not hasattr(layer, "trainable"):
                continue
            if count < cutoff:
                layer.trainable = False
            else:
                layer.trainable = True
            count += 1

    x = backbone(inputs, training=None)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.BatchNormalization(name="head_bn")(x)
    x = keras.layers.Dropout(dropout, name="head_dropout")(x)
    x = keras.layers.Dense(256, activation="relu", name="head_dense",
                           kernel_regularizer=keras.regularizers.L2(1e-4))(x)
    x = keras.layers.Dropout(dropout * 0.5, name="head_dropout2")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"FarmIQ_{architecture}")
    return model


def compile_stage1(model, lr: float):
    """Compile for Stage 1 — head training, high LR, Adam."""
    from tensorflow import keras
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )


def compile_stage2(model, lr: float):
    """Compile for Stage 2 — fine tuning, low LR, AdamW-like."""
    from tensorflow import keras
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, weight_decay=1e-5),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )


def make_callbacks(run_dir: Path, stage: str, patience: int, reduce_lr_patience: int, reduce_lr_factor: float):
    """Standard training callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger."""
    from tensorflow import keras

    stage_dir = run_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = stage_dir / "best.weights.h5"

    cb = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            verbose=1,
            mode="max",
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            verbose=1,
            mode="max",
            min_lr=1e-8,
        ),
        keras.callbacks.ModelCheckpoint(
            str(ckpt_path),
            monitor="val_accuracy",
            verbose=0,
            save_best_only=True,
            save_weights_only=True,
            mode="max",
        ),
        keras.callbacks.CSVLogger(str(stage_dir / f"training_log_{stage}.csv"), append=False),
    ]
    return cb, ckpt_path
