from __future__ import annotations
import io
import sys
import shutil
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np

DATA_RAW = Path(__file__).resolve().parents[2] / "ml" / "data" / "raw" / "rice"
DATA_RAW.mkdir(parents=True, exist_ok=True)
# Clean anything under 500 per class earlier
for d in list(DATA_RAW.iterdir()):
    if d.is_dir():
        n = len(list(d.glob("*.jpg")))
        if n < 1200:
            shutil.rmtree(d)

# Build label map from known Bangladesh rice dataset labels (Project-AgML BD)
# Their classes are int-encoded. Also try the minhhungg dataset (4 diseases + 1 healthy + 1 pest + 1 nutrition).

# List all cached parquets we can find
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
all_parquets = list(HF_CACHE.rglob("*.parquet"))
print(f"Cached parquet files: {len(all_parquets)}")

INT_TO_NAME = {
    # Project-AgML Bangladesh uses label numbers that map in their README / or feature.names
    # If not available here, we'll derive below via inspection of label spread
}
# Normalizers for other rice datasets
LABEL_TEXT_MAP = {
    "bacterial_leaf_blight": "Bacterial Blight",
    "bacterial leaf blight": "Bacterial Blight",
    "Bacterialblight": "Bacterial Blight",
    "Bacterial Blight": "Bacterial Blight",
    "Bacterial_Blight": "Bacterial Blight",
    "bacterialblight": "Bacterial Blight",
    # Vietnamese labels in minhhungg dataset
    "Bệnh Bạc lá (Bacterial leaf blight)": "Bacterial Blight",
    "Bệnh Đạo ôn lá và cổ bông (Rice leaf and neck blast)": "Blast",
    "Bệnh Đốm Nâu ( Brown spot )": "Brown Spot",
    "Tungro virus": "Tungro",
    #
    "leaf_blast": "Blast",
    "Blast": "Blast",
    "brown_spot": "Brown Spot",
    "Brownspot": "Brown Spot",
    "Brown Spot": "Brown Spot",
    "Brown_spot": "Brown Spot",
    "brownspot": "Brown Spot",
    "leaf_tungro": "Tungro",
    "Tungro": "Tungro",
    "tungro": "Tungro",
    "hispa": "Hispa",
    "healthy": "Healthy",
    "Healthy": "Healthy",
    "normal": "Healthy",
    "Normal": "Healthy",
}
ACCEPT = {"Bacterial Blight", "Blast", "Brown Spot", "Tungro"}

counts: dict[str, int] = {c: len(list((DATA_RAW/c).glob("*.jpg"))) if (DATA_RAW/c).exists() else 0 for c in ACCEPT}
TARGET_PER_CLASS = 1600

def save_bytes_or_pil(obj, out_path: Path):
    if isinstance(obj, Image.Image):
        im = obj
    elif isinstance(obj, dict) and "bytes" in obj:
        im = Image.open(io.BytesIO(obj["bytes"]))
    elif isinstance(obj, bytes):
        im = Image.open(io.BytesIO(obj))
    else:
        raise TypeError(f"bad img: {type(obj)}")
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.save(out_path, "JPEG", quality=90)

def norm_lab(v, feature_names=None) -> str:
    if v is None: return ""
    if isinstance(v, (int, np.integer)) and feature_names:
        try: v = feature_names[int(v)]
        except Exception: pass
    s = str(v).strip()
    if s in LABEL_TEXT_MAP:
        return LABEL_TEXT_MAP[s]
    # Try int via INT_TO_NAME if set
    try:
        vi = int(s)
        if vi in INT_TO_NAME:
            return INT_TO_NAME[vi]
    except Exception:
        pass
    return s

# ---- Try minhhungg dataset via hf_hub_download if already cached
for repo_path in HF_CACHE.glob("datasets--minhhungg--rice-disease-dataset/snapshots/*/data/train-*.parquet"):
    print(f"\n=== minhhungg train files: {repo_path.parent} ===")
    files = sorted(repo_path.parent.glob("train-*.parquet"))
    dfs = []
    for pq in files:
        dfs.append(pd.read_parquet(pq))
    df = pd.concat(dfs, ignore_index=True)
    print(f"rows total: {len(df)} cols: {list(df.columns)}")
    print("label counts:", df['label'].value_counts(dropna=False).to_dict() if 'label' in df else None)
    # feature names might be from ClassLabel if available
    feat_names = None
    if 'label' in df.columns:
        uniq = sorted(df['label'].dropna().unique().tolist())
        print(f"unique labels in df: {uniq}")
    # extract
    label_col = 'label' if 'label' in df.columns else [c for c in df.columns if c in ('class','disease')][0]
    image_col = 'image' if 'image' in df.columns else df.columns[0]
    for row_idx in range(len(df)):
        if all(counts.get(c, 0) >= TARGET_PER_CLASS for c in ACCEPT):
            break
        r = df.iloc[row_idx]
        lab = norm_lab(r[label_col], feat_names)
        if lab not in ACCEPT:
            continue
        if counts.get(lab, 0) >= TARGET_PER_CLASS:
            continue
        out_dir = DATA_RAW / lab
        out_dir.mkdir(parents=True, exist_ok=True)
        counts[lab] = counts.get(lab, 0) + 1
        out_path = out_dir / f"{lab}_{counts[lab]:05d}.jpg"
        try:
            save_bytes_or_pil(r[image_col], out_path)
        except Exception as e:
            counts[lab] -= 1
        if row_idx % 2000 == 0:
            print(f"  minhhungg progress {row_idx}/{len(df)} counts {counts}")
    print(f"  after minhhungg: {counts}")
    if all(counts.get(c, 0) >= 1400 for c in ACCEPT):
        break

print("\n=== Rice final counts ===")
total = 0
for cls_dir in sorted(DATA_RAW.iterdir()):
    if cls_dir.is_dir():
        n = len(list(cls_dir.glob("*.jpg")))
        print(f"  {cls_dir.name}: {n}")
        total += n
print(f"  TOTAL: {total}")
sys.exit(0 if total >= 4000 else 2)
