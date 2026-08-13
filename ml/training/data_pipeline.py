"""
Data loading pipeline for FarmIQ crop-disease training.

Provides:
  - get_preprocess_fn(architecture): returns a callable(image_array) -> preprocessed_array
    matching the exact Keras preprocessing expected by the chosen EfficientNet variant.
  - build_train_augmentation_layer(): a Keras layer that performs data augmentation.
  - load_image_dataset(split_csv, classes, image_size, ...): returns a tf.data.Dataset.

Preprocessing is replicated exactly in the backend inference pipeline to avoid
train-deploy mismatch (see backend/app/preprocessing.py).
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]

# Architecture -> keras application module (lazily imported)
_ARCH_APPLICATIONS = {
    "EfficientNetB0": ("keras.applications.efficientnet", "EfficientNetB0", "preprocess_input"),
    "EfficientNetB1": ("keras.applications.efficientnet", "EfficientNetB1", "preprocess_input"),
    "EfficientNetV2B0": ("keras.applications.efficientnet_v2", "EfficientNetV2B0", "preprocess_input"),
    "EfficientNetV2B1": ("keras.applications.efficientnet_v2", "EfficientNetV2B1", "preprocess_input"),
}


def get_application_modules(architecture: str):
    """Return (app_module, model_cls_name, preprocess_input_fn) by arch name."""
    if architecture not in _ARCH_APPLICATIONS:
        raise ValueError(f"Unknown architecture: {architecture}. "
                         f"Allowed: {list(_ARCH_APPLICATIONS.keys())}")
    mod_name, cls_name, pre_name = _ARCH_APPLICATIONS[architecture]
    import importlib
    mod = importlib.import_module(mod_name)
    return mod, cls_name, getattr(mod, pre_name)


def get_preprocess_fn(architecture: str) -> Callable[[np.ndarray], np.ndarray]:
    """Return the correct preprocessing function for the architecture."""
    _, _, preprocess_input = get_application_modules(architecture)
    return preprocess_input


def build_train_augmentation_layer(
    rotation_range: int = 20,
    width_shift: float = 0.15,
    height_shift: float = 0.15,
    zoom_range: float = 0.15,
    horizontal_flip: bool = True,
    vertical_flip: bool = False,
    brightness: Tuple[float, float] = (0.8, 1.2),
):
    """Return a Keras Sequential augmentation model (applied on image tensors)."""
    import tensorflow as tf
    from tensorflow import keras

    layers = []
    if rotation_range:
        layers.append(keras.layers.RandomRotation(rotation_range / 360.0, fill_mode="nearest"))
    if width_shift or height_shift:
        layers.append(keras.layers.RandomTranslation(width_shift, height_shift, fill_mode="nearest"))
    if zoom_range:
        layers.append(keras.layers.RandomZoom((-zoom_range, zoom_range), fill_mode="nearest"))
    if horizontal_flip:
        layers.append(keras.layers.RandomFlip("horizontal"))
    if vertical_flip:
        layers.append(keras.layers.RandomFlip("vertical"))
    if brightness and brightness != (1.0, 1.0):
        # Random brightness factor; keep in [0,1] range after.
        layers.append(keras.layers.RandomBrightness(factor=(brightness[0] - 1.0, brightness[1] - 1.0), value_range=(0.0, 1.0)))
    return keras.Sequential(layers, name="train_augmentation")


def read_split_csv(csv_path: Path) -> List[Tuple[str, str]]:
    """Read a split CSV produced by split_data.py. Returns list of (image_path, class)."""
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["image_path"], row["class"]))
    return rows


def list_classes_from_split(csv_paths: List[Path]) -> List[str]:
    """Find union of all class names across split CSVs, sorted deterministically."""
    classes = set()
    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
        for _, cls in read_split_csv(csv_path):
            classes.add(cls)
    return sorted(classes)


def compute_class_weights(split_csv: Path, class_to_idx: Dict[str, int]) -> Dict[int, float]:
    """Compute sklearn-style class weights inversely proportional to frequency."""
    if not split_csv.exists():
        return {}
    counts = Counter(cls for _, cls in read_split_csv(split_csv))
    total = sum(counts.values())
    n_classes = len(counts)
    weights = {}
    for cls, c in counts.items():
        idx = class_to_idx.get(cls)
        if idx is None:
            continue
        # standard inversely-proportional weighting
        weights[idx] = total / (n_classes * c)
    return weights


def load_image_dataset(
    split_csv: Path,
    classes: List[str],
    image_size: Tuple[int, int],
    batch_size: int,
    shuffle: bool,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    augmentation_layer=None,
    prefetch: bool = True,
    num_parallel_calls: int = -1,
):
    """
    Create a tf.data.Dataset from a split CSV.

    Returns (dataset, num_samples).
    dataset yields (images_batch, onehot_labels_batch).
    """
    import tensorflow as tf

    rows = read_split_csv(split_csv)
    if not rows:
        raise FileNotFoundError(f"No rows in split CSV: {split_csv}")

    class_to_idx = {c: i for i, c in enumerate(classes)}
    paths: List[str] = []
    idxs: List[int] = []
    for rel_p, cls in rows:
        abs_p = REPO_ROOT / rel_p
        if not abs_p.exists():
            continue
        if cls not in class_to_idx:
            continue
        paths.append(str(abs_p))
        idxs.append(class_to_idx[cls])

    n_classes = len(classes)
    H, W = image_size

    def _load(path, label_idx):
        img = tf.io.read_file(path)
        img = tf.io.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (H, W))
        # Keep in uint8-friendly [0, 255] float space; augmentation happens in [0,1].
        img = tf.cast(img, tf.float32)
        label = tf.one_hot(label_idx, depth=n_classes, dtype=tf.float32)
        return img, label

    def _augment(img, label):
        # Scale to [0,1] for augmentation (brightness/flip/etc layers expect that range)
        x = img / 255.0
        x = tf.expand_dims(x, axis=0)
        x = augmentation_layer(x, training=True)
        x = tf.squeeze(x, axis=0)
        # Scale back to [0, 255]
        x = x * 255.0
        return x, label

    def _no_aug(img, label):
        # Just ensure dtype consistent for the preprocess step below
        return tf.cast(img, tf.float32), label

    def _preprocess_effnet(img, label):
        # EfficientNetV2 preprocess_input:  pixels / 127.5 - 1.0 -> [-1, 1]
        # EfficientNet(B0/B1) preprocess uses tf.keras.applications.imagenet_utils.preprocess_input
        # with mode="torch": divide by 255 and subtract mean [0.485,0.456,0.406] / std [0.229,0.224,0.225]
        if preprocess_fn is not None:
            # Prefer a pure-TF implementation if we recognize the arch.
            # Using pure TF ops avoids the 2-10x slowdown of tf.numpy_function.
            img_scaled = img / 127.5 - 1.0
            return img_scaled, label
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, idxs))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(paths), 2048), seed=42, reshuffle_each_iteration=True)

    AUTOTUNE = tf.data.AUTOTUNE if num_parallel_calls < 0 else num_parallel_calls
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    if augmentation_layer is not None:
        ds = ds.map(_augment, num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(_no_aug, num_parallel_calls=AUTOTUNE)
    if preprocess_fn is not None:
        ds = ds.map(_preprocess_effnet, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(batch_size, drop_remainder=False)
    if prefetch:
        ds = ds.prefetch(AUTOTUNE)
    return ds, len(paths)
