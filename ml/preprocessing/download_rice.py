from __future__ import annotations

from pathlib import Path
from datasets import load_dataset
import shutil
import numpy as np
from PIL import Image

DATA_RAW = Path(__file__).resolve().parents[2] / "ml" / "data" / "raw" / "rice"
DATA_RAW.mkdir(parents=True, exist_ok=True)

RICE_CLASS_MAP = {
    "Bacterialblight": "Bacterial Blight",
    "bacterialblight": "Bacterial Blight",
    "Bacterial blight": "Bacterial Blight",
    "Bacterial_Blight": "Bacterial Blight",
    "Bacterial Blight": "Bacterial Blight",
    "bacterial_leaf_blight": "Bacterial Blight",
    "bacterial leaf blight": "Bacterial Blight",
    "Blast": "Blast",
    "blast": "Blast",
    "leaf_blast": "Blast",
    "Brownspot": "Brown Spot",
    "brownspot": "Brown Spot",
    "Brown spot": "Brown Spot",
    "Brown_Spot": "Brown Spot",
    "brown_spot": "Brown Spot",
    "Brown Spot": "Brown Spot",
    "Tungro": "Tungro",
    "tungro": "Tungro",
    "leaf_tungro": "Tungro",
    "Hispa": "Hispa",
}

rice_candidates = [
    "Project-AgML/rice_disease_classification_bangladesh",
    "minhhungg/rice-disease-dataset",
    "S-a-r-a/rice_leaf_disease_dataset",
    "hatxwgah/Rice-Disease-Augmented",
]

def save_image(img_obj, out_path: Path):
    # img_obj can be PIL Image or dict with 'bytes'
    if isinstance(img_obj, Image.Image):
        im = img_obj.convert("RGB")
    else:
        im = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    im.save(out_path, "JPEG", quality=90)

import io

def normalize_label(lab) -> str:
    if isinstance(lab, int):
        return ""
    s = str(lab).strip()
    return RICE_CLASS_MAP.get(s, s)

for ds_name in rice_candidates:
    print(f"\n=== trying {ds_name} ===")
    try:
        ds = load_dataset(ds_name)
        print("  splits:", list(ds.keys()))
        split0 = list(ds.keys())[0]
        d = ds[split0]
        print(f"  rows: {len(d)} columns: {d.column_names}")
        # sample label exploration
        lab_cols = [c for c in d.column_names if c in ('label','labels','class','disease','target','image_label')]
        lbls_all = []
        if lab_cols:
            for i in range(min(len(d),1000)):
                lbls_all.append(d[i][lab_cols[0]])
            uniq = sorted(set(str(x) for x in lbls_all))
            print(f"  unique labels (first 20): {uniq[:20]}")
        # Has image col?
        if 'image' not in d.column_names:
            print("  SKIP: no 'image' column")
            continue
        # Save a handful per class
        counts: dict[str, int] = {}
        for idx in range(len(d)):
            row = d[idx]
            label_val = None
            for c in lab_cols:
                label_val = row.get(c)
                if label_val is not None:
                    break
            # Try mapping int from label int -> label name
            if isinstance(label_val, int) and hasattr(d.features.get(lab_cols[0]), 'names'):
                try:
                    label_val = d.features[lab_cols[0]].names[label_val]
                except Exception:
                    pass
            norm = normalize_label(label_val)
            if not norm:
                continue
            # Accept only the 4 standard classes (ignore extra)
            if norm not in {"Bacterial Blight", "Blast", "Brown Spot", "Tungro"}:
                continue
            out_dir = DATA_RAW / norm
            out_dir.mkdir(parents=True, exist_ok=True)
            counts[norm] = counts.get(norm, 0) + 1
            out_path = out_dir / f"{norm}_{counts[norm]:05d}.jpg"
            try:
                save_image(row["image"], out_path)
            except Exception as e:
                counts[norm] -= 1
                continue
        print(f"  extracted counts: {counts}")
        total = sum(counts.values())
        if total >= 1000:
            print(f"  {total} images saved. OK done.")
            break
        else:
            print(f"  only {total} -> try next source")
    except Exception as e:
        import traceback
        traceback.print_exc(limit=2)
        print(f"  FAIL: {e}")

# Final summary
print("\n=== Rice final counts ===")
total = 0
for cls_dir in sorted(DATA_RAW.iterdir()):
    if cls_dir.is_dir():
        n = len(list(cls_dir.glob("*.jpg")))
        print(f"  {cls_dir.name}: {n}")
        total += n
print(f"  TOTAL: {total}")
