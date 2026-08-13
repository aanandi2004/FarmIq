"""
Reproducible train / validation / test splits.

Strategy:
  - Read cleaned images from ml/data/processed/<crop>/<class>/*.jpg
  - Stratified split per crop to preserve class ratios.
  - Default ratios: 75% train, 12.5% validation, 12.5% test.
  - Reproducible random seed (42).
  - Saves split CSVs and symlinks/copies images to:
        ml/data/splits/<crop>/{train,val,test}/<class>/*.jpg
  - Also writes split_manifest.json for reproducibility.

Note: We split per crop so each crop has its own independent train/val/test.
This avoids any cross-crop leakage (impossible anyway because crops are separate).
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED = REPO_ROOT / "ml" / "data" / "processed"
DATA_SPLITS = REPO_ROOT / "ml" / "data" / "splits"

SEED = 42
TRAIN_RATIO = 0.75
VAL_RATIO = 0.125
TEST_RATIO = 0.125

TARGET_CROPS = ["potato", "tomato", "pepper", "rice"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9, "Ratios must sum to 1"


@dataclass
class SplitCounts:
    train: int = 0
    val: int = 0
    test: int = 0

    @property
    def total(self) -> int:
        return self.train + self.val + self.test


def list_class_images(crop_dir: Path, cls: str) -> List[Path]:
    cls_dir = crop_dir / cls
    if not cls_dir.exists():
        return []
    return sorted([f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])


def stratified_split(
    items: List[Path],
) -> Tuple[List[Path], List[Path], List[Path]]:
    """Random stratified split of a single class's items."""
    if len(items) == 0:
        return [], [], []

    rng = random.Random(SEED)
    shuffled = list(items)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, round(n * TRAIN_RATIO))
    n_val = max(1, round(n * VAL_RATIO)) if n >= 3 else 0
    n_test = n - n_train - n_val
    if n_test < 0:
        n_test = 0
        n_val = n - n_train
    if n_val < 0:
        n_val = 0
        n_train = n

    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]

    # For tiny classes (n=1 or 2), ensure test and val are non-empty if possible
    if len(val) == 0 and len(train) > 2:
        val.append(train.pop())
    if len(test) == 0 and len(train) > 2:
        test.append(train.pop())
    return train, val, test


def copy_files(files: List[Path], dst_root: Path, crop: str, cls: str) -> None:
    dst_dir = dst_root / crop / dst_root.name if False else dst_root / cls  # just being explicit about structure
    # Desired structure: splits/<crop>/{train,val,test}/<class>/file.jpg
    dst_dir = (dst_root.parent.parent / dst_root.name)  # no-op; rewritten below
    # Actually use: dst_root = DATA_SPLITS / crop / {train|val|test}
    # caller already passes that.
    target_dir = dst_root / cls
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = target_dir / src.name
        try:
            # Prefer hard link to save disk space; fall back to copy
            if dst.exists():
                dst.unlink()
            try:
                src.link_to(dst)
            except (OSError, AttributeError):
                shutil.copy2(src, dst)
        except Exception as ex:
            # Last resort copy
            try:
                shutil.copy2(src, dst)
            except Exception as ex2:
                print(f"    [warn] could not place {src} -> {dst}: {ex2}")


def split_crop(crop: str) -> Dict:
    print(f"\n=== Splitting crop: {crop.upper()} ===")
    processed_crop = DATA_PROCESSED / crop
    if not processed_crop.exists():
        print(f"  [skip] no processed data for {crop}")
        return {"crop": crop, "exists": False}

    classes = sorted([p.name for p in processed_crop.iterdir() if p.is_dir()])
    if not classes:
        print(f"  [skip] no classes for {crop}")
        return {"crop": crop, "exists": False, "classes": []}

    train_root = DATA_SPLITS / crop / "train"
    val_root = DATA_SPLITS / crop / "val"
    test_root = DATA_SPLITS / crop / "test"
    for r in (train_root, val_root, test_root):
        shutil.rmtree(r, ignore_errors=True)
        r.mkdir(parents=True, exist_ok=True)

    class_counts: Dict[str, SplitCounts] = {}
    manifest: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    for cls in classes:
        items = list_class_images(processed_crop, cls)
        if not items:
            continue
        train, val, test = stratified_split(items)
        copy_files(train, train_root, crop, cls)
        copy_files(val, val_root, crop, cls)
        copy_files(test, test_root, crop, cls)

        sc = SplitCounts(train=len(train), val=len(val), test=len(test))
        class_counts[cls] = sc
        manifest[cls]["train"] = [f.name for f in train]
        manifest[cls]["val"] = [f.name for f in val]
        manifest[cls]["test"] = [f.name for f in test]

        print(f"  {cls:<40} total={sc.total:>5}  train={sc.train:>5}  val={sc.val:>4}  test={sc.test:>4}")

    # Totals
    totals = SplitCounts()
    for sc in class_counts.values():
        totals.train += sc.train
        totals.val += sc.val
        totals.test += sc.test
    print(f"  {'TOTAL':<40} total={totals.total:>5}  train={totals.train:>5}  val={totals.val:>4}  test={totals.test:>4}")

    # Save CSVs
    for split_name, root in (("train", train_root), ("val", val_root), ("test", test_root)):
        csv_path = DATA_SPLITS / crop / f"{split_name}.csv"
        rows = []
        for cls in sorted(class_counts.keys()):
            cls_dir = root / cls
            if not cls_dir.exists():
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.is_file():
                    rows.append({"image_path": str(f.relative_to(REPO_ROOT)), "class": cls})
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "class"])
            writer.writeheader()
            writer.writerows(rows)

    # Save manifest
    manifest_path = DATA_SPLITS / crop / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "crop": crop,
                "seed": SEED,
                "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
                "class_counts": {k: asdict(v) for k, v in class_counts.items()},
                "totals": asdict(totals),
                "files_by_class_split": manifest,
            },
            f,
            indent=2,
        )

    return {
        "crop": crop,
        "exists": True,
        "classes": list(class_counts.keys()),
        "class_counts": {k: asdict(v) for k, v in class_counts.items()},
        "totals": asdict(totals),
    }


def main() -> None:
    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    print(f"[info] PROCESSED: {DATA_PROCESSED}")
    print(f"[info] SPLITS:    {DATA_SPLITS}")
    print(f"[info] SEED={SEED}  ratios train={TRAIN_RATIO} val={VAL_RATIO} test={TEST_RATIO}")

    crop_reports = []
    for crop in TARGET_CROPS:
        crop_reports.append(split_crop(crop))

    index = {
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "crops": crop_reports,
    }
    with open(DATA_SPLITS / "split_index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f"\n[ok] Split index written to: {DATA_SPLITS / 'split_index.json'}")

    print("\n=== Next step: train models ===")
    print("  python -m ml.training.train_all")
    print("  (or train single crop: python -m ml.training.train_model --crop potato)")


if __name__ == "__main__":
    main()
