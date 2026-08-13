"""
Download crop disease datasets from HuggingFace Hub.

Downloads:
  1. PlantVillage (Potato, Tomato, Bell Pepper) — mohanty/PlantVillage
  2. Rice Leaf Disease — LeafNet75/Rice-Disease-Classification-Dataset

The script extracts only the relevant crop subfolders into:
  ml/data/raw/<crop>/<class>/<image>.jpg

If HuggingFace access is unavailable, it prints manual download URLs.
"""
from __future__ import annotations

import os
import sys
import shutil
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / "ml" / "data" / "raw"

# PlantVillage mapping: HF class_label name -> (crop, normalized_class_name)
PLANTVILLAGE_CLASS_MAP: Dict[str, tuple[str, str]] = {
    "Potato___Early_blight": ("potato", "Early Blight"),
    "Potato___Late_blight": ("potato", "Late Blight"),
    "Potato___healthy": ("potato", "Healthy"),
    "Tomato___Bacterial_spot": ("tomato", "Bacterial Spot"),
    "Tomato___Early_blight": ("tomato", "Early Blight"),
    "Tomato___Late_blight": ("tomato", "Late Blight"),
    "Tomato___Leaf_Mold": ("tomato", "Leaf Mold"),
    "Tomato___Septoria_leaf_spot": ("tomato", "Septoria Leaf Spot"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("tomato", "Two Spotted Spider Mite"),
    "Tomato___Target_Spot": ("tomato", "Target Spot"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("tomato", "Yellow Leaf Curl Virus"),
    "Tomato___Tomato_mosaic_virus": ("tomato", "Mosaic Virus"),
    "Tomato___healthy": ("tomato", "Healthy"),
    "Pepper,_bell___Bacterial_spot": ("pepper", "Bacterial Spot"),
    "Pepper,_bell___healthy": ("pepper", "Healthy"),
}

RICE_CLASS_MAP: Dict[str, str] = {
    "Bacterialblight": "Bacterial Blight",
    "Bacterial Blight": "Bacterial Blight",
    "Blast": "Blast",
    "Brownspot": "Brown Spot",
    "Brown Spot": "Brown Spot",
    "Tungro": "Tungro",
}

TARGET_CROPS = {"potato", "tomato", "pepper", "rice"}


def ensure_dirs() -> None:
    for crop in TARGET_CROPS:
        (DATA_RAW / crop).mkdir(parents=True, exist_ok=True)
    print(f"[setup] Data directories ready under: {DATA_RAW}")


def download_plantvillage() -> None:
    """Download PlantVillage and extract Potato/Tomato/Pepper subfolders."""
    print("\n=== Downloading PlantVillage (Potato / Tomato / Pepper) ===")
    try:
        from datasets import load_dataset
    except ImportError:
        print("[warn] HuggingFace 'datasets' library not installed.")
        _print_manual_instructions_plantvillage()
        return

    try:
        # The author-hosted official PlantVillage on HF
        ds = load_dataset("mohanty/PlantVillage", split="train+test", trust_remote_code=True)
    except Exception as e1:
        print(f"[warn] Primary PlantVillage download failed ({e1}). Trying mirror...")
        try:
            ds = load_dataset("GVJahnavi/PlantVillage_dataset", split="train+test", trust_remote_code=True)
        except Exception as e2:
            print(f"[error] Both PlantVillage sources failed:\n  1) {e1}\n  2) {e2}")
            _print_manual_instructions_plantvillage()
            return

    # Extract class names
    try:
        label_names = ds.features["label"].names
    except Exception:
        # Some mirrors use "labels" or different structure
        label_names = None

    counts: Dict[str, int] = {}
    n_total = len(ds)
    for i, example in enumerate(ds):
        if i % 2000 == 0:
            print(f"  processing {i}/{n_total}...")

        # Determine label string
        label_idx = example.get("label")
        if label_names is not None and isinstance(label_idx, int):
            raw_label = label_names[label_idx]
        else:
            raw_label = str(label_idx) if label_idx is not None else None
            if not raw_label or raw_label.isdigit():
                # Fallback: some datasets put class in a text field
                raw_label = example.get("labels") or example.get("class") or ""
                raw_label = str(raw_label)

        if raw_label not in PLANTVILLAGE_CLASS_MAP:
            continue

        crop, norm_class = PLANTVILLAGE_CLASS_MAP[raw_label]
        out_dir = DATA_RAW / crop / norm_class
        out_dir.mkdir(parents=True, exist_ok=True)

        image = example["image"]
        fname = f"{crop}_{norm_class.replace(' ', '_')}_{i:07d}.jpg"
        fpath = out_dir / fname
        try:
            if not fpath.exists():
                image.save(fpath, format="JPEG", quality=95)
            counts[f"{crop}/{norm_class}"] = counts.get(f"{crop}/{norm_class}", 0) + 1
        except Exception as ex:
            print(f"    skip save {fname}: {ex}")

    print("[ok] PlantVillage extraction complete. Counts:")
    for k, v in sorted(counts.items()):
        print(f"    {k}: {v}")


def download_rice() -> None:
    """Download rice leaf disease dataset."""
    print("\n=== Downloading Rice Leaf Disease Dataset ===")
    try:
        from datasets import load_dataset
    except ImportError:
        print("[warn] HuggingFace 'datasets' library not installed.")
        _print_manual_instructions_rice()
        return

    ds = None
    errors = []
    for repo in [
        "LeafNet75/Rice-Disease-Classification-Dataset",
        "nickmuchi/rice-leaf-diseases-dataset",
    ]:
        try:
            print(f"  trying {repo} ...")
            ds = load_dataset(repo, split="train", trust_remote_code=True)
            break
        except Exception as ex:
            errors.append(f"{repo}: {ex}")
            continue

    if ds is None:
        print("[error] Could not download rice dataset from any HF source:")
        for e in errors:
            print(f"   - {e}")
        _print_manual_instructions_rice()
        return

    # Detect label names
    label_names = None
    try:
        if "label" in ds.features and hasattr(ds.features["label"], "names"):
            label_names = ds.features["label"].names
    except Exception:
        pass

    counts: Dict[str, int] = {}
    for i, example in enumerate(ds):
        if i % 500 == 0:
            print(f"  processing {i}/{len(ds)}...")

        label_idx = example.get("label")
        raw_label: str
        if label_names and isinstance(label_idx, int):
            raw_label = label_names[label_idx]
        else:
            raw_label = str(example.get("labels") or example.get("class") or label_idx or "")

        norm = None
        for key, val in RICE_CLASS_MAP.items():
            if key.lower().replace(" ", "") in raw_label.lower().replace(" ", ""):
                norm = val
                break
        if norm is None and raw_label:
            # Exact match fallback
            norm = RICE_CLASS_MAP.get(raw_label)

        if norm is None:
            continue

        out_dir = DATA_RAW / "rice" / norm
        out_dir.mkdir(parents=True, exist_ok=True)
        image = example["image"]
        fname = f"rice_{norm.replace(' ', '_')}_{i:07d}.jpg"
        fpath = out_dir / fname
        try:
            if not fpath.exists():
                # Convert RGBA/etc to RGB for JPEG
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                image.save(fpath, format="JPEG", quality=95)
            counts[norm] = counts.get(norm, 0) + 1
        except Exception as ex:
            print(f"    skip save {fname}: {ex}")

    print("[ok] Rice extraction complete. Counts:")
    for k, v in sorted(counts.items()):
        print(f"    rice/{k}: {v}")


def _print_manual_instructions_plantvillage() -> None:
    print("""
=== MANUAL DOWNLOAD: PlantVillage ===
Option A (HuggingFace, recommended):
  1. Go to https://huggingface.co/datasets/mohanty/PlantVillage/tree/main
  2. Download the image files and organize them under:
     ml/data/raw/potato/{Early Blight,Late Blight,Healthy}
     ml/data/raw/tomato/{Bacterial Spot,Early Blight,Late Blight,Leaf Mold,
                        Septoria Leaf Spot,Two Spotted Spider Mite,Target Spot,
                        Mosaic Virus,Yellow Leaf Curl Virus,Healthy}
     ml/data/raw/pepper/{Bacterial Spot,Healthy}

Option B (Kaggle):
  https://www.kaggle.com/datasets/abdallahwagih/plantvillage-dataset
  (after download, reorganize folders using mapping in DATASET_SOURCES.md)

Option C (Colab / fast):
  Run: pip install gdown && python -c \"
  import gdown, os
  # Note: replace the FILE_ID below with a current public PlantVillage link
  # The standard PlantVillage color folder is ~800MB.
  \"
""")


def _print_manual_instructions_rice() -> None:
    print("""
=== MANUAL DOWNLOAD: Rice ===
Primary Kaggle source:
  https://www.kaggle.com/datasets/nirmalsankalana/rice-leaf-disease-image
  (Bacterialblight, Blast, Brownspot, Tungro — ~5,896 images)

Alternative HF mirrors:
  https://huggingface.co/datasets/LeafNet75/Rice-Disease-Classification-Dataset

After downloading, organize under:
  ml/data/raw/rice/{Bacterial Blight,Blast,Brown Spot,Tungro}
""")


def summarize_current() -> None:
    print("\n=== Current Raw Dataset Summary ===")
    any_data = False
    for crop in sorted(TARGET_CROPS):
        crop_dir = DATA_RAW / crop
        if not crop_dir.exists():
            print(f"  {crop}: MISSING")
            continue
        classes = sorted([p for p in crop_dir.iterdir() if p.is_dir()])
        if not classes:
            print(f"  {crop}: no class folders")
            continue
        any_data = True
        print(f"  {crop}:")
        total = 0
        for cls in classes:
            n = len([f for f in cls.iterdir() if f.is_file()])
            print(f"    {cls.name}: {n}")
            total += n
        print(f"    TOTAL: {total}")
    if not any_data:
        print("  (no raw data yet)")


def main() -> None:
    print(f"[info] Repo root: {REPO_ROOT}")
    ensure_dirs()
    summarize_current()

    # Rice has fewer classes, so try both; user can re-run partially
    skip_pv = any((DATA_RAW / c).exists() and len(list((DATA_RAW / c).iterdir())) > 0
                  for c in ["potato", "tomato", "pepper"])
    skip_rice = (DATA_RAW / "rice").exists() and len(list((DATA_RAW / "rice").iterdir())) > 0

    if skip_pv:
        print("\n[skip] PlantVillage crops already present. Delete ml/data/raw/{potato,tomato,pepper} to re-download.")
    else:
        download_plantvillage()

    if skip_rice:
        print("\n[skip] Rice already present. Delete ml/data/raw/rice to re-download.")
    else:
        download_rice()

    print("\n=== Done. Run data cleaning next: ===")
    print("  python -m ml.preprocessing.clean_data")
    summarize_current()


if __name__ == "__main__":
    main()
