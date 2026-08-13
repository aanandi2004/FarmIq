"""
Train all four FarmIQ crop models sequentially, write a summary JSON, and print
a final per-crop metric table.

Usage:
  python -m ml.train_all
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.training.config import config_for_crop
from ml.training.train_model import train_single_crop


CROPS = ["potato", "pepper", "rice", "tomato"]  # smallest to largest for fast feedback


def train_all_crops() -> dict:
    results = {}
    failures = {}

    for crop in CROPS:
        cfg = config_for_crop(crop)
        try:
            results[crop] = train_single_crop(crop, config=cfg)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            failures[crop] = str(ex)
            print(f"\n[ERROR] {crop.upper()} failed: {ex}\nContinuing with next crop...\n")

    # Write aggregate summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "crops_trained": list(results.keys()),
        "crops_failed": list(failures.keys()),
        "failures": failures,
        "per_crop": {},
    }
    print("\n" + "=" * 80)
    print(" TRAINING SUMMARY")
    print("=" * 80)
    print(f"  {'CROP':<10} {'ARCH':<18} {'CLASSES':>8} {'SIZE(MB)':>9} "
          f"{'TEST ACC':>9} {'MACRO F1':>9} {'F1 (w)':>9}")
    print("  " + "-" * 76)
    for crop, r in results.items():
        ev = r.get("evaluation", {}) or {}
        row = {
            "architecture": r["architecture"],
            "classes": r["classes"],
            "model_size_mb": r.get("model_size_mb"),
            "test_accuracy": ev.get("accuracy"),
            "macro_f1": ev.get("macro_f1"),
            "weighted_f1": ev.get("weighted_f1"),
            "top2_accuracy": ev.get("top2_accuracy"),
            "per_class": ev.get("per_class"),
            "model_path": r.get("model_path"),
            "metadata_path": r.get("metadata_path"),
            "run_dir": r.get("run_dir"),
        }
        summary["per_crop"][crop] = row
        print(f"  {crop:<10} {row['architecture']:<18} "
              f"{len(row['classes']):>8} {row['model_size_mb'] or '-':>9} "
              f"{row['test_accuracy'] if row['test_accuracy'] is not None else '-':>9.4f} "
              f"{row['macro_f1'] if row['macro_f1'] is not None else '-':>9.4f} "
              f"{row['weighted_f1'] if row['weighted_f1'] is not None else '-':>9.4f}")

    summary_path = REPO_ROOT / "ml" / "evaluation" / "reports" / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[ok] Summary written -> {summary_path}")

    if failures:
        print(f"\n[FAILURES] crops that failed: {list(failures.keys())}")
        for crop, msg in failures.items():
            print(f"   - {crop}: {msg}")
    return summary


if __name__ == "__main__":
    summary = train_all_crops()
    ok = all(k in summary["per_crop"] for k in CROPS)
    sys.exit(0 if ok else 2)
