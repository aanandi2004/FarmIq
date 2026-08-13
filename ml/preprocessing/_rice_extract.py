from __future__ import annotations
import io
import sys
import shutil
from pathlib import Path
from PIL import Image
from datasets import load_dataset
import numpy as np

DATA_RAW = Path(__file__).resolve().parents[2] / "ml" / "data" / "raw" / "rice"
DATA_RAW.mkdir(parents=True, exist_ok=True)

# Clean partial downloads
for d in DATA_RAW.iterdir():
    if d.is_dir():
        n = len(list(d.glob("*.jpg")))
        if n < 500:
            shutil.rmtree(d)

LABEL_MAP = {
    0: "Bacterial Blight",
    1: "Blast",
    2: "Brown Spot",
    3: "Tungro",
    4: "Healthy",
    5: "Hispa",
    "bacterial_leaf_blight": "Bacterial Blight",
    "Bacterialblight": "Bacterial Blight",
    "Blast": "Blast",
    "Brownspot": "Brown Spot",
    "Brown_spot": "Brown Spot",
    "Brown spot": "Brown Spot",
    "Tungro": "Tungro",
    "leaf_blast": "Blast",
    "brown_spot": "Brown Spot",
    "leaf_tungro": "Tungro",
    "hispa": "Hispa",
    "healthy": "Healthy",
    "normal": "Healthy",
    "Normal": "Healthy",
    "Healthy": "Healthy",
}

ACCEPT_CLASSES = {"Bacterial Blight", "Blast", "Brown Spot", "Tungro"}


def norm_lab(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
        v_int = int(v)
        if v_int in LABEL_MAP:
            v = LABEL_MAP[v_int]
        else:
            return ""
    s = str(v).strip()
    return LABEL_MAP.get(s, s)


def save_img(img_obj, out_path: Path):
    if isinstance(img_obj, Image.Image):
        im = img_obj
    elif isinstance(img_obj, dict) and "bytes" in img_obj:
        im = Image.open(io.BytesIO(img_obj["bytes"]))
    else:
        raise TypeError(f"Unknown img type: {type(img_obj)}")
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.save(out_path, "JPEG", quality=90)


repos = [
    ("Project-AgML/rice_disease_classification_bangladesh", ["raw/train-00000-of-00002.parquet", "raw/train-00001-of-00002.parquet"]),
]

for repo, data_files in repos:
    print(f"\n=== {repo} ===")
    try:
        ds = load_dataset(repo, data_files={"train": data_files}, split="train")
    except Exception as e:
        print(f"  FAIL: {e}")
        continue
    print(f"  rows={len(ds)} cols={ds.column_names}")

    # detect label column
    lab_cols = [c for c in ds.column_names if c.lower() in ("label","labels","class","disease","disease_class","disease_name","target","category")]
    img_cols = [c for c in ds.column_names if c in ("image","img","photo","leaf")]
    if not img_cols:
        print("  SKIP no image col")
        continue
    img_col = img_cols[0]
    print(f"  image col={img_col}, label cols={lab_cols}")

    counts: dict[str, int] = {c: len(list((DATA_RAW/c).glob("*.jpg"))) if (DATA_RAW/c).exists() else 0 for c in ACCEPT_CLASSES}
    total_need_per_class = 1600  # aim for ~6400 total

    for idx in range(len(ds)):
        row = ds[idx]
        lab_val = None
        for col in lab_cols:
            lv = row.get(col)
            if lv is not None:
                lab_val = lv
                # try feature.names if int
                if isinstance(lab_val, (int, np.integer)) and hasattr(ds.features.get(col, object()), 'names'):
                    try:
                        lab_val = ds.features[col].names[int(lab_val)]
                    except Exception:
                        pass
                break
        norm = norm_lab(lab_val)
        if norm not in ACCEPT_CLASSES:
            continue
        if counts.get(norm, 0) >= total_need_per_class:
            continue
        out_dir = DATA_RAW / norm
        out_dir.mkdir(parents=True, exist_ok=True)
        counts[norm] = counts.get(norm, 0) + 1
        out_path = out_dir / f"{norm}_{counts[norm]:05d}.jpg"
        try:
            save_img(row[img_col], out_path)
        except Exception as e:
            counts[norm] -= 1
            continue
        if idx % 1000 == 0:
            print(f"  progress idx={idx}, counts={counts}")

    print(f"  after this repo: {counts}")
    if all(counts.get(c, 0) >= 1200 for c in ACCEPT_CLASSES):
        break

print("\n=== Rice final counts ===")
total = 0
for cls_dir in sorted(DATA_RAW.iterdir()):
    if cls_dir.is_dir():
        n = len(list(cls_dir.glob("*.jpg")))
        print(f"  {cls_dir.name}: {n}")
        total += n
print(f"  TOTAL: {total}")
sys.exit(0 if total >= 3000 else 1)
