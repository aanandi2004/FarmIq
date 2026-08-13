"""
Data cleaning pipeline for FarmIQ crop datasets.

Performs the following on ml/data/raw/<crop>/<class>/*.{jpg,jpeg,png}:
  1. Validates every file can be opened and decoded by PIL.
  2. Removes corrupted / zero-byte / unreadable files.
  3. Detects and reports near-duplicate images (by perceptual hash, pHash dHash).
  4. Verifies acceptable image format (converts non-RGB to RGB JPEG).
  5. Reports class distribution and saves to processed/ with standardized names.
  6. Writes a cleaning_report.json for auditability.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = REPO_ROOT / "ml" / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "ml" / "data" / "processed"

TARGET_CROPS = ["potato", "tomato", "pepper", "rice"]
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}
# Phash-ish threshold (Hamming) for "duplicate" detection
DUP_HASH_THRESHOLD = 5


@dataclass
class ClassReport:
    raw_count: int = 0
    valid_count: int = 0
    removed_corrupt: int = 0
    removed_duplicate: int = 0
    avg_image_size: Tuple[int, int] = (0, 0)
    image_sizes: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class CropReport:
    crop: str
    classes: Dict[str, ClassReport] = field(default_factory=dict)
    total_raw: int = 0
    total_valid: int = 0
    total_removed_corrupt: int = 0
    total_removed_duplicate: int = 0


def dhash(img: Image.Image, size: int = 8) -> int:
    """Compute difference hash (dHash) for near-duplicate detection."""
    # Small gray resized image of (size+1) x size
    small = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    pixels = list(small.getdata())
    # Compare adjacent pixels in each row
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_crop(crop: str) -> CropReport:
    print(f"\n=== Cleaning crop: {crop.upper()} ===")
    raw_crop = DATA_RAW / crop
    proc_crop = DATA_PROCESSED / crop
    if not raw_crop.exists():
        print(f"  [skip] no raw data for {crop}")
        return CropReport(crop=crop)

    proc_crop.mkdir(parents=True, exist_ok=True)

    crop_report = CropReport(crop=crop)
    # class -> list of (hash, md5, path) for dedupe within class
    seen_hashes: Dict[str, List[Tuple[int, str, Path]]] = defaultdict(list)

    class_dirs = sorted([p for p in raw_crop.iterdir() if p.is_dir()])
    for cls_dir in class_dirs:
        cls = cls_dir.name
        cls_report = ClassReport()
        proc_cls_dir = proc_crop / cls
        proc_cls_dir.mkdir(parents=True, exist_ok=True)

        files = sorted([f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS])
        cls_report.raw_count = len(files)
        print(f"  {cls}: {cls_report.raw_count} raw files")

        sizes: List[Tuple[int, int]] = []

        for idx, src in enumerate(files):
            # Step 1: zero-byte check
            if src.stat().st_size == 0:
                cls_report.removed_corrupt += 1
                continue

            # Step 2: open + decode
            try:
                with Image.open(src) as im:
                    im.load()
                    # Convert non-RGB (RGBA, P, L, etc) -> RGB for consistency
                    if im.mode not in ("RGB",):
                        im = im.convert("RGB")
                    # Auto-orient based on EXIF (some JPEGs are rotated)
                    im = ImageOps.exif_transpose(im)
                    width, height = im.size
                    sizes.append((width, height))
                    # Compute dHash for dedupe
                    dh = dhash(im)
                    md5 = file_md5(src)
            except Exception as ex:
                cls_report.removed_corrupt += 1
                if idx < 10:
                    print(f"    corrupt {src.name}: {ex}")
                continue

            # Step 3: exact / near duplicate detection within same class
            dup = False
            for existing_dh, existing_md5, existing_path in seen_hashes[cls]:
                if existing_md5 == md5:
                    dup = True
                    break
                if hamming(dh, existing_dh) <= DUP_HASH_THRESHOLD:
                    dup = True
                    break
            if dup:
                cls_report.removed_duplicate += 1
                continue

            # Step 4: copy to processed as standardized JPEG
            dst = proc_cls_dir / f"{crop}_{cls.replace(' ', '_')}_{idx:06d}.jpg"
            try:
                with Image.open(src) as im:
                    im = ImageOps.exif_transpose(im)
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    im.save(dst, format="JPEG", quality=93, optimize=True)
            except Exception:
                cls_report.removed_corrupt += 1
                continue

            seen_hashes[cls].append((dh, md5, dst))
            cls_report.valid_count += 1

        if sizes:
            avg_w = sum(s[0] for s in sizes) // len(sizes)
            avg_h = sum(s[1] for s in sizes) // len(sizes)
            cls_report.avg_image_size = (avg_w, avg_h)

        crop_report.classes[cls] = cls_report
        crop_report.total_raw += cls_report.raw_count
        crop_report.total_valid += cls_report.valid_count
        crop_report.total_removed_corrupt += cls_report.removed_corrupt
        crop_report.total_removed_duplicate += cls_report.removed_duplicate
        print(f"    -> valid: {cls_report.valid_count}  corrupt removed: {cls_report.removed_corrupt}  dup removed: {cls_report.removed_duplicate}")
        if sizes:
            print(f"    -> avg size: {cls_report.avg_image_size[0]}x{cls_report.avg_image_size[1]}")

    print(f"  -> {crop} TOTAL: valid={crop_report.total_valid} "
          f"corrupt_rm={crop_report.total_removed_corrupt} "
          f"dup_rm={crop_report.total_removed_duplicate}")
    return crop_report


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    all_reports: List[dict] = []

    print(f"[info] RAW:      {DATA_RAW}")
    print(f"[info] PROCESSED:{DATA_PROCESSED}")

    for crop in TARGET_CROPS:
        report = clean_crop(crop)
        all_reports.append(asdict(report))

    # Write cleaning report
    report_path = DATA_PROCESSED / "cleaning_report.json"
    with open(report_path, "w") as f:
        json.dump({"crops": all_reports, "duplicate_threshold": DUP_HASH_THRESHOLD}, f, indent=2)
    print(f"\n[ok] Cleaning report written to: {report_path}")

    # Also write a human-readable summary text
    summary_lines = ["FARMIQ DATASET CLEANING SUMMARY", "=" * 40, ""]
    for r in all_reports:
        if r["total_raw"] == 0:
            continue
        summary_lines.append(f"Crop: {r['crop'].upper()}")
        summary_lines.append(f"  Raw images total:     {r['total_raw']}")
        summary_lines.append(f"  Valid images total:   {r['total_valid']}")
        summary_lines.append(f"  Removed (corrupt):    {r['total_removed_corrupt']}")
        summary_lines.append(f"  Removed (duplicate):  {r['total_removed_duplicate']}")
        summary_lines.append("  Per class:")
        for cls, cr in sorted(r["classes"].items()):
            summary_lines.append(
                f"    {cls:<40} valid={cr['valid_count']:>5}  corrupt_rm={cr['removed_corrupt']:>4}  dup_rm={cr['removed_duplicate']:>4}  avg={cr['avg_image_size'][0]}x{cr['avg_image_size'][1]}"
            )
        summary_lines.append("")
    summary_path = DATA_PROCESSED / "cleaning_summary.txt"
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"[ok] Human-readable summary: {summary_path}")
    print("\n=== Next step: split data ===")
    print("  python -m ml.preprocessing.split_data")


if __name__ == "__main__":
    main()
