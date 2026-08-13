"""
Model evaluation for FarmIQ — calculates accuracy, per-class precision/recall/F1,
macro/weighted F1, confusion matrix, classification report, and saves plots.

Called by train_model.py after training. Can also be run standalone:
  python -m ml.evaluation.evaluate --crop potato
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_model_and_metadata(crop: str):
    """Return (keras_model, metadata_dict)."""
    from tensorflow import keras
    model_path = REPO_ROOT / "backend" / "saved_models" / f"{crop}.keras"
    meta_path = REPO_ROOT / "backend" / "model_metadata" / f"{crop}.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing model/metadata for '{crop}'. Train first.\n"
            f"  Expected: {model_path}\n"
            f"  Expected: {meta_path}"
        )
    model = keras.models.load_model(str(model_path), compile=False)
    metadata = json.loads(meta_path.read_text())
    return model, metadata


def _build_test_ds(crop: str, metadata: Dict):
    from ml.training.data_pipeline import get_preprocess_fn, load_image_dataset
    classes = metadata["classes"]
    arch = metadata["architecture"]
    H, W = metadata["input_size"]
    preprocess_fn = get_preprocess_fn(arch)
    splits_dir = REPO_ROOT / "ml" / "data" / "splits" / crop
    ds, n = load_image_dataset(
        split_csv=splits_dir / "test.csv",
        classes=classes,
        image_size=(H, W),
        batch_size=32,
        shuffle=False,
        preprocess_fn=preprocess_fn,
        augmentation_layer=None,
    )
    return ds, n, classes


def collect_predictions(model, ds) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true_idx, y_pred_proba)."""
    import tensorflow as tf
    y_true_all = []
    y_pred_all = []
    for xb, yb in ds:
        y_pred = model(xb, training=False)
        y_true_all.append(yb.numpy())
        y_pred_all.append(y_pred.numpy())
    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    y_true_idx = np.argmax(y_true, axis=1)
    return y_true_idx, y_pred


def classification_metrics(y_true_idx: np.ndarray, y_pred_proba: np.ndarray,
                           class_names: List[str]) -> Dict:
    """Compute sklearn metrics + confusion matrix."""
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support, classification_report,
        confusion_matrix, f1_score,
    )
    y_pred_idx = np.argmax(y_pred_proba, axis=1)
    n_classes = len(class_names)

    acc = float(accuracy_score(y_true_idx, y_pred_idx))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, labels=list(range(n_classes)), zero_division=0,
    )
    macro_f1 = float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
    report_str = classification_report(
        y_true_idx, y_pred_idx, labels=list(range(n_classes)),
        target_names=class_names, zero_division=0, digits=4,
    )
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(n_classes))).tolist()

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_str,
        "top_k_accuracy": _topk(y_true_idx, y_pred_proba, k=2),
    }


def _topk(y_true, proba, k=2) -> float:
    top = np.argsort(-proba, axis=1)[:, :k]
    correct = np.any(top == y_true[:, None], axis=1)
    return float(np.mean(correct))


def save_plots(crop: str, result: Dict, class_names: List[str], run_dir: Path, config) -> None:
    """Save confusion matrix and training curves figures."""
    figures_dir = config.evaluation_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        # Confusion matrix
        cm = np.array(result["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.9), max(5, len(class_names) * 0.8)))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{crop.upper()} — Confusion Matrix (test set)\n"
                     f"acc={result['accuracy']:.3f}  macro-F1={result['macro_f1']:.3f}")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_path = figures_dir / f"{crop}_confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        result["confusion_matrix_plot"] = str(cm_path)

        # Training curves (if run_dir has history)
        for stage in ("stage1", "stage2"):
            hist_path = run_dir / f"{stage}_history.json"
            if not hist_path.exists():
                continue
            hist = json.loads(hist_path.read_text())
            if not hist:
                continue
            epochs = list(range(1, len(hist.get("accuracy", [])) + 1))
            if not epochs:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            for ax, metric in zip(axes, ("accuracy", "loss")):
                train_vals = hist.get(metric, [])
                val_vals = hist.get(f"val_{metric}", [])
                if train_vals:
                    ax.plot(epochs[:len(train_vals)], train_vals, label=f"train_{metric}")
                if val_vals:
                    ax.plot(epochs[:len(val_vals)], val_vals, label=f"val_{metric}", linestyle="--")
                ax.set_xlabel("Epoch")
                ax.set_ylabel(metric)
                ax.set_title(f"{crop} {stage} — {metric}")
                ax.legend()
                ax.grid(True, alpha=0.3)
            fig.suptitle(f"{crop.upper()} {stage}", y=1.02, fontsize=14)
            plt.tight_layout()
            curve_path = figures_dir / f"{crop}_{stage}_curves.png"
            fig.savefig(curve_path, dpi=140)
            plt.close(fig)
    except Exception as ex:
        print(f"  [warn] could not save plots: {ex}")


def evaluate_model(
    crop: str,
    model_path: Path,
    metadata: Dict,
    config,
    run_dir: Path,
    class_names: List[str],
) -> Dict:
    """Full evaluation: returns metric dict, writes JSON + plots."""
    import tensorflow as tf
    model = tf.keras.models.load_model(str(model_path), compile=False)

    ds, n_test, classes = _build_test_ds(crop, metadata)
    if n_test == 0:
        raise RuntimeError(f"No test samples for {crop}. Cannot evaluate.")
    print(f"  test samples: {n_test}")

    y_true, y_proba = collect_predictions(model, ds)
    result = classification_metrics(y_true, y_proba, classes)

    print(f"  accuracy:      {result['accuracy']:.4f}")
    print(f"  macro-F1:      {result['macro_f1']:.4f}")
    print(f"  weighted-F1:   {result['weighted_f1']:.4f}")
    print(f"  top-2 accuracy:{result.get('top_k_accuracy', 0):.4f}")
    print(f"  Per class:")
    for name, m in result["per_class"].items():
        print(f"    {name:<40} prec={m['precision']:.3f} rec={m['recall']:.3f} f1={m['f1']:.3f} n={m['support']}")

    save_plots(crop, result, classes, run_dir, config)

    # Write JSON report
    reports_dir = config.evaluation_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{crop}_report.json"
    out = {
        "crop": crop,
        "architecture": metadata["architecture"],
        "input_size": metadata["input_size"],
        "n_test_samples": n_test,
        "metrics": {
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "weighted_f1": result["weighted_f1"],
            "top2_accuracy": result.get("top_k_accuracy"),
        },
        "per_class": result["per_class"],
        "confusion_matrix": result["confusion_matrix"],
        "classification_report_text": result["classification_report"],
        "plot_paths": {
            "confusion_matrix": result.get("confusion_matrix_plot"),
        },
    }
    report_path.write_text(json.dumps(out, indent=2))
    print(f"  Report -> {report_path}")

    return {
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "weighted_f1": result["weighted_f1"],
        "top2_accuracy": result.get("top_k_accuracy"),
        "n_test": n_test,
        "per_class": result["per_class"],
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained FarmIQ model")
    parser.add_argument("--crop", required=True,
                        choices=["potato", "tomato", "pepper", "rice"])
    args = parser.parse_args()

    from ml.training.config import config_for_crop
    crop = args.crop
    model, meta = _load_model_and_metadata(crop)
    cfg = config_for_crop(crop)
    run_dir = REPO_ROOT / "ml" / "training" / "runs" / f"{crop}_eval_latest"
    run_dir.mkdir(parents=True, exist_ok=True)

    result = evaluate_model(
        crop=crop,
        model_path=REPO_ROOT / "backend" / "saved_models" / f"{crop}.keras",
        metadata=meta,
        config=cfg,
        run_dir=run_dir,
        class_names=meta["classes"],
    )
    print(f"\nDone. Accuracy = {result['accuracy']:.4f}")


if __name__ == "__main__":
    main()
