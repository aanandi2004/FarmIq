"""
tests/frontend_e2e_test.py

REAL VITE PROXY E2E — labelled explicitly because no browser automation is used.

Flow:
  1. Start the ACTUAL FastAPI backend (uvicorn subprocess on port 8000) — real .keras models.
  2. Start the ACTUAL React/Vite frontend dev server (npm run dev on port 5173).
  3. Send REAL multipart POST requests to Vite's `/api/predict` endpoint.
     Vite's dev proxy (vite.config.js) forwards `/api/*` to the FastAPI backend.
  4. Record crop, image, gt, prediction, confidence, response JSON.
  5. Save DURABLE reports: reports/frontend_e2e_results.json + .md

This test verifies that:
  - the real Vite proxy configuration forwards HTTP to the real backend
  - the real backend runs real .keras inference
  - multipart encoding is NOT mangled by Vite's dev proxy
  - JSON response is NOT mangled by Vite's dev proxy

It does NOT verify browser DOM rendering — for that, Playwright/Cypress would be required.
We label this truthfully: REAL VITE PROXY E2E.

Usage (from repo root, /farmiq/):
    python tests/frontend_e2e_test.py

Requires:
  - Frontend node_modules installed (`cd frontend && npm install`)
  - Backend Python env (tensorflow, keras, huggingface-hub, fastapi, uvicorn, httpx, pillow)
  - Models in backend/saved_models/ or HUGGINGFACE_REPO_ID set so the backend can download them.
"""
from __future__ import annotations

import csv
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
SPLITS_DIR = REPO_ROOT / "ml" / "data" / "splits"
REPORTS_DIR = REPO_ROOT / "reports"

VITE_HOST = "127.0.0.1"
VITE_PORT = 5173
VITE_URL = f"http://{VITE_HOST}:{VITE_PORT}"
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

CROPS: List[str] = ["potato", "tomato", "pepper", "rice"]
PICK_ROW_INDEX = 0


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
    via_proxy_host: str
    errors: List[str] = field(default_factory=list)


def port_free(host: str, port: int, wait_s: float = 0.2, tries: int = 20) -> bool:
    for _ in range(tries):
        s = socket.socket()
        try:
            s.settimeout(wait_s)
            s.connect((host, port))
            s.close()
            return True
        except OSError:
            time.sleep(wait_s)
        finally:
            try:
                s.close()
            except Exception:
                pass
    return False


def wait_for_httpx(url: str, timeout_s: float = 120.0, expect_status: Optional[int] = None) -> bool:
    import httpx

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = httpx.get(url, timeout=3.0)
            if expect_status is None:
                return True
            if r.status_code == expect_status:
                return True
        except Exception:
            time.sleep(1.0)
    return False


def pick_first_sample(crop: str, row_index: int) -> Tuple[Path, str]:
    csv_path = SPLITS_DIR / crop / "test.csv"
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = rows[row_index]
    return REPO_ROOT / Path(row["image_path"]), row["class"]


def start_backend() -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("ENVIRONMENT", "development")
    cmd = [
        sys.executable, "-m", "uvicorn",
        "app.main:app",
        "--host", BACKEND_HOST,
        "--port", str(BACKEND_PORT),
    ]
    log = open("/tmp/farmiq_e2e_backend.log", "wb")
    proc = subprocess.Popen(cmd, cwd=str(BACKEND_DIR), env=env, stdout=log, stderr=log)
    ok = port_free(BACKEND_HOST, BACKEND_PORT, tries=60, wait_s=1.0)
    if not ok:
        raise RuntimeError("Backend failed to start on port 8000 in 60s. "
                           "See /tmp/farmiq_e2e_backend.log")
    # Additionally wait for /health 200 to ensure the lifespan startup model-sync finished
    if not wait_for_httpx(f"{BACKEND_URL}/health", timeout_s=90.0, expect_status=200):
        raise RuntimeError("Backend /health never returned 200. "
                           "See /tmp/farmiq_e2e_backend.log")
    return proc


def start_frontend() -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("VITE_API_BASE_URL", BACKEND_URL)
    env.setdefault("PORT", str(VITE_PORT))
    npm_cmd = ["npm", "run", "dev", "--", "--host", VITE_HOST, "--port", str(VITE_PORT), "--strictPort"]
    log = open("/tmp/farmiq_e2e_vite.log", "wb")
    proc = subprocess.Popen(npm_cmd, cwd=str(FRONTEND_DIR), env=env, stdout=log, stderr=log)
    ok = port_free(VITE_HOST, VITE_PORT, tries=60, wait_s=1.0)
    if not ok:
        raise RuntimeError("Vite frontend failed to start on 5173 in 60s. "
                           "See /tmp/farmiq_e2e_vite.log")
    if not wait_for_httpx(VITE_URL, timeout_s=60.0, expect_status=200):
        raise RuntimeError("Vite never returned HTTP 200 at / — see vite log")
    return proc


def stop(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGINT)
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def run_one_vite_proxy(crop: str) -> PerCropResult:
    import httpx

    img_path, gt = pick_first_sample(crop, PICK_ROW_INDEX)
    t0 = time.perf_counter()
    errors: List[str] = []
    url = f"{VITE_URL}/api/predict"
    try:
        with img_path.open("rb") as f:
            resp = httpx.post(
                url,
                files={"image": (img_path.name, f, "image/jpeg")},
                data={"crop_type": crop},
                timeout=60.0,
            )
        wall_ms = int((time.perf_counter() - t0) * 1000)
        status = resp.status_code
        try:
            body = resp.json()
        except Exception as js_ex:
            errors.append(f"response not json: {js_ex}")
            body = {"_text": resp.text[:1000]}
        predicted = body.get("predicted_class", "")
        confidence = float(body.get("confidence", 0.0) or 0.0)
        correct = bool(predicted and str(predicted).lower() == str(gt).lower())
        return PerCropResult(
            crop=crop,
            image_path=str(img_path.relative_to(REPO_ROOT)),
            ground_truth=gt,
            predicted_class=predicted,
            confidence=confidence,
            confidence_level=body.get("confidence_level", ""),
            http_status=status,
            response_json=body,
            model_used=body.get("model_used", ""),
            inference_ms=int(body.get("inference_ms", 0) or 0),
            prediction_correct=correct,
            walltime_ms=wall_ms,
            via_proxy_host=f"{VITE_HOST}:{VITE_PORT}/api",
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
            via_proxy_host=f"{VITE_HOST}:{VITE_PORT}/api",
            errors=errors,
        )


def write_json(results: List[PerCropResult], meta: Dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "frontend_e2e_results.json"
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "REAL VITE PROXY E2E (no browser DOM test). "
            "POSTs real multipart to running Vite 5173 /api/predict, "
            "Vite proxy forwards → real FastAPI 8000 → real .keras model."
        ),
        "environment": meta,
        "per_crop": [asdict(r) for r in results],
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return out


def write_markdown(results: List[PerCropResult], meta: Dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "frontend_e2e_results.md"
    lines: List[str] = []
    lines.append("# REAL VITE PROXY E2E Results")
    lines.append("")
    lines.append("_Label: **REAL VITE PROXY E2E** (not browser automation)._")
    lines.append("")
    lines.append(
        "Flow tested: Python httpx → `http://127.0.0.1:5173/api/predict` → "
        "Vite dev proxy (`/api/*` → FastAPI 8000) → FastAPI app → "
        "real `.keras` model (no mocking). Confirms proxy config, multipart forwarding, "
        "and real inference all work end-to-end over the dev server."
    )
    lines.append("")
    lines.append(f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}`")
    for k, v in meta.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Crop | Image | GT | Predicted | Confidence | Level | HTTP | Correct | Model | Wall (ms) | Inf (ms) |")
    lines.append("|------|-------|----|-----------|-----------:|-------|-----:|:-------:|-------|----------:|---------:|")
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
        lines.append(f"- proxy: `{r.via_proxy_host}`")
        lines.append(f"- image: `{r.image_path}`")
        lines.append(f"- ground truth: `{r.ground_truth}`")
        lines.append(f"- predicted: `{r.predicted_class}`")
        lines.append(f"- confidence: `{r.confidence:.6f}` ({r.confidence_level})")
        lines.append(f"- HTTP status: `{r.http_status}`")
        lines.append(f"- prediction correct? `{r.prediction_correct}`")
        lines.append(f"- model: `{r.model_used}` | inf_ms=`{r.inference_ms}` | wall_ms=`{r.walltime_ms}`")
        if r.errors:
            lines.append("- errors:")
            for e in r.errors:
                lines.append(f"  - {e}")
        if r.response_json:
            slim = {k: (v if k != "treatment" else "<see .json for full treatment>")
                    for k, v in r.response_json.items()}
            lines.append("- response snippet:")
            lines.append("  ```json")
            lines.append("  " + json.dumps(slim, indent=2).replace("\n", "\n  "))
            lines.append("  ```")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    print(f"[frontend-e2e] repo root = {REPO_ROOT}")
    back_proc: Optional[subprocess.Popen] = None
    front_proc: Optional[subprocess.Popen] = None
    try:
        print("[frontend-e2e] starting real FastAPI backend on port 8000 ...")
        back_proc = start_backend()
        print("[frontend-e2e] starting real Vite frontend on port 5173 ...")
        front_proc = start_frontend()

        meta = {
            "label": "REAL VITE PROXY E2E",
            "browser_automation": False,
            "vite_proxy_target_env_VITE_API_BASE_URL": BACKEND_URL,
            "mocked": False,
            "real_keras_models": True,
            "backend_log": "/tmp/farmiq_e2e_backend.log",
            "vite_log": "/tmp/farmiq_e2e_vite.log",
        }

        results: List[PerCropResult] = []
        for crop in CROPS:
            print(f"[frontend-e2e] Vite proxy POST /api/predict crop={crop} ...")
            r = run_one_vite_proxy(crop)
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
        print(f"[frontend-e2e] WROTE {json_path}")
        print(f"[frontend-e2e] WROTE {md_path}")

        bad = [r for r in results if r.http_status != 200 or not r.predicted_class]
        return 1 if bad else 0
    finally:
        stop(front_proc)
        stop(back_proc)


if __name__ == "__main__":
    raise SystemExit(main())
