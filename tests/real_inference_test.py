"""
tests/real_inference_test.py

REAL FastAPI + real Keras model POST /predict inference verification.

This file:
  1. Builds the ACTUAL FastAPI app (create_app) which will load the ACTUAL .keras files
     from backend/saved_models/ (or auto-download from Hugging Face if configured).
  2. Uses the FastAPI TestClient, but NEVER MOCKS predict_from_image_bytes or the model.
  3. Sends REAL multipart/form-data POST /predict requests with REAL leaf images drawn
     from ml/data/splits/<crop>/test/*/ .
  4. Records the crop, image path, ground-truth class, predicted class, confidence,
     HTTP status, full JSON response, and model_used.
  5. Writes DURABLE results:
       reports/real_inference_results.json
       reports/real_inference_results.md

Run from the repo root (/farmiq/) using the backend virtualenv or equivalent:
    python tests/real_inference_test.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent  # /farmiq/
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

REPORTS_DIR = REPO_ROOT / "reports"
SPLITS_DIR = REPO_ROOT / "ml" / "data" / "splits"

TARGET_CROPS: List[str] = ["potato", "tomato", "pepper", "rice"]
# Pick a simple, consistent, deterministic first row from each crop's test.csv
PICK_ROW_INDEX = 0  # 0-indexed row in the CSV (first sample after header)


@dataclass
class PerCropResult:
    crop: str
    image_path: str
    ground_truth: str
    predicted_class: str
    confidence: float
    confidence_level: str
    http_status: int
    response_json: Dict
    model_used: str
    inference_ms: int
    prediction_correct: bool
    walltime_ms: int
    errors: List[str] = field(default_factory=list)


def pick_first_sample(crop: str, row_index: int) -> Tuple[Path, str]:
    csv_path = SPLITS_DIR / crop / "test.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run the data splitting pipeline first."
        )
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if row_index >= len(rows):
        raise IndexError(
            f"Not enough rows in {csv_path} to pick row_index={row_index} (got {len(rows)})"
        )
    row = rows[row_index]
    rel_image = Path(row["image_path"])
    image_path = REPO_ROOT / rel_image
    if not image_path.exists():
        raise FileNotFoundError(
            f"Split CSV references missing image {image_path}. "
            "Did you populate ml/data/splits/<crop>/test/<class>/?"
        )
    return image_path, row["class"]


def build_test_client():
    from fastapi.testclient import TestClient
    from app.main import create_app

    # Startup lifespan runs ensure_all_models here. Local .keras files already exist
    # so HF download is a no-op; if missing, it downloads them (if env var set).
    app = create_app()
    return TestClient(app)


def run_one(client, crop: str) -> PerCropResult:
    img_path, gt = pick_first_sample(crop, PICK_ROW_INDEX)
    t0 = time.perf_counter()
    errors: List[str] = []
    try:
        with img_path.open("rb") as f:
            resp = client.post(
                "/predict",
                files={"image": (img_path.name, f, "image/jpeg")},
                data={"crop_type": crop},
            )
        wall_ms = int((time.perf_counter() - t0) * 1000)
        status = resp.status_code
        try:
            body = resp.json()
        except Exception as js_ex:
            errors.append(f"response not json: {js_ex}")
            body = {"_text": resp.text[:1000]}

        predicted_class = body.get("predicted_class", "")
        confidence = float(body.get("confidence", 0.0) or 0.0)
        conf_lvl = body.get("confidence_level", "")
        model_used = body.get("model_used", "")
        inf_ms = int(body.get("inference_ms", 0) or 0)
        correct = bool(predicted_class and str(predicted_class).lower() == str(gt).lower())
        return PerCropResult(
            crop=crop,
            image_path=str(img_path.relative_to(REPO_ROOT)),
            ground_truth=gt,
            predicted_class=predicted_class,
            confidence=confidence,
            confidence_level=conf_lvl,
            http_status=status,
            response_json=body,
            model_used=model_used,
            inference_ms=inf_ms,
            prediction_correct=correct,
            walltime_ms=wall_ms,
            errors=errors,
        )
    except Exception as ex:
        wall_ms = int((time.perf_counter() - t0) * 1000)
        errors.append(str(ex))
        return PerCropResult(
            crop=crop,
            image_path=str(img_path.relative_to(REPO_ROOT)),
            ground_truth=gt,
            predicted_class="",
            confidence=0.0,
            confidence_level="",
            http_status=0,
            response_json={},
            model_used="",
            inference_ms=0,
            prediction_correct=False,
            walltime_ms=wall_ms,
            errors=errors,
        )


def write_json(results: List[PerCropResult], meta: Dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "real_inference_results.json"
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "REAL FastAPI POST /predict with real test images and real .keras models. NO mocking.",
        "environment": meta,
        "per_crop": [asdict(r) for r in results],
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return out


def write_markdown(results: List[PerCropResult], meta: Dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "real_inference_results.md"
    lines: List[str] = []
    lines.append("# Real FastAPI /predict Inference Results")
    lines.append("")
    lines.append("_No mocks, no stubs, no monkeypatch. Uses actual .keras models + real test images._")
    lines.append("")
    lines.append(f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}`")
    for k, v in meta.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Crop | Image | Ground Truth | Predicted | Confidence | Level | HTTP | Correct | Model | Walltime (ms) | Inference (ms) |")
    lines.append("|------|-------|--------------|-----------|-----------:|-------|-----:|:-------:|-------|--------------:|---------------:|")
    for r in results:
        lines.append(
            f"| {r.crop} | `{r.image_path}` | {r.ground_truth} | {r.predicted_class or 'ERROR'} | "
            f"{r.confidence:.4f} | {r.confidence_level or '-'} | {r.http_status} | "
            f"{'YES' if r.prediction_correct else 'NO'} | {r.model_used or '-'} | "
            f"{r.walltime_ms} | {r.inference_ms} |"
        )
    lines.append("")
    lines.append("## Per-Crop Details")
    for r in results:
        lines.append("")
        lines.append(f"### {r.crop.capitalize()}")
        lines.append(f"- image: `{r.image_path}`")
        lines.append(f"- ground truth: `{r.ground_truth}`")
        lines.append(f"- predicted: `{r.predicted_class}`")
        lines.append(f"- confidence: `{r.confidence:.6f}` ({r.confidence_level})")
        lines.append(f"- HTTP status: `{r.http_status}`")
        lines.append(f"- prediction correct? `{r.prediction_correct}`")
        lines.append(f"- model: `{r.model_used}` | inference: `{r.inference_ms} ms` | wall: `{r.walltime_ms} ms`")
        if r.errors:
            lines.append("- errors:")
            for e in r.errors:
                lines.append(f"  - {e}")
        if r.response_json:
            # Don't print the full treatment list; trim for readability
            slim = {k: (v if k != "treatment" else "<treatment KB present, see .json for full contents>")
                    for k, v in r.response_json.items()}
            lines.append(f"- response snippet:")
            lines.append("  ```json")
            lines.append("  " + json.dumps(slim, indent=2).replace("\n", "\n  "))
            lines.append("  ```")
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    print(f"[real_inference] repo root  = {REPO_ROOT}")
    print(f"[real_inference] building FastAPI TestClient + lifespan startup ...")
    client = build_test_client()

    # Read /health to confirm 4 crops are actually available after startup
    health = client.get("/health").json()
    print(f"[real_inference] /health -> available={health.get('models_available')} "
          f"missing={health.get('models_missing')}")
    if health.get("models_missing"):
        print("[real_inference] WARNING: Some models are still missing. "
              "Set HUGGINGFACE_REPO_ID to auto-download from HF Hub.")

    meta = {
        "sample_source": f"row {PICK_ROW_INDEX} of each crop's test.csv",
        "mocked": False,
        "monkeypatched": False,
        "fastapi_test_client": True,
        "real_keras_models": True,
        "health_before_runs": health,
    }

    results: List[PerCropResult] = []
    for crop in TARGET_CROPS:
        print(f"[real_inference] running crop={crop} ...")
        r = run_one(client, crop)
        results.append(r)
        print(
            f"  -> HTTP {r.http_status} | gt='{r.ground_truth}' pred='{r.predicted_class}' "
            f"conf={r.confidence:.4f} correct={r.prediction_correct} "
            f"inf_ms={r.inference_ms} wall_ms={r.walltime_ms}"
        )
        for e in r.errors:
            print(f"     ERROR: {e}")

    json_path = write_json(results, meta)
    md_path = write_markdown(results, meta)
    print(f"[real_inference] WROTE {json_path}")
    print(f"[real_inference] WROTE {md_path}")

    # Also return non-zero if any prediction errored (HTTP != 200 or empty pred)
    bad = [r for r in results if r.http_status != 200 or not r.predicted_class]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
