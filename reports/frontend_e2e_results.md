# REAL VITE PROXY E2E Results

_Label: **REAL VITE PROXY E2E** (not browser automation)._

Flow tested: Python httpx → `http://127.0.0.1:5173/api/predict` → Vite dev proxy (`/api/*` → FastAPI 8000) → FastAPI app → real `.keras` model (no mocking). Confirms proxy config, multipart forwarding, and real inference all work end-to-end over the dev server.

- Generated: `2026-08-13 16:42:19 UTC`
- label: `REAL VITE PROXY E2E`
- browser_automation: `False`
- vite_proxy_target_env_VITE_API_BASE_URL: `http://127.0.0.1:8000`
- mocked: `False`
- real_keras_models: `True`
- backend_log: `/tmp/farmiq_e2e_backend.log`
- vite_log: `/tmp/farmiq_e2e_vite.log`

## Summary Table

| Crop | Image | GT | Predicted | Confidence | Level | HTTP | Correct | Model | Wall (ms) | Inf (ms) |
|------|-------|----|-----------|-----------:|-------|-----:|:-------:|-------|----------:|---------:|
| potato | `ml/data/splits/potato/test/Early Blight/potato_Early_Blight_000006.jpg` | Early Blight | Early Blight | 0.9996 | high | 200 | YES | EfficientNetV2B0 | 251 | 243 |
| tomato | `ml/data/splits/tomato/test/Bacterial Spot/tomato_Bacterial_Spot_000001.jpg` | Bacterial Spot | Bacterial Spot | 0.4085 | low | 200 | YES | EfficientNetV2B0 | 194 | 186 |
| pepper | `ml/data/splits/pepper/test/Bacterial Spot/pepper_Bacterial_Spot_000006.jpg` | Bacterial Spot | Healthy | 0.8239 | high | 200 | NO | EfficientNetV2B0 | 117 | 107 |
| rice | `ml/data/splits/rice/test/Bacterial Blight/rice_Bacterial_Blight_000003.jpg` | Bacterial Blight | Bacterial Blight | 0.6553 | moderate | 200 | YES | EfficientNetV2B0 | 125 | 119 |

## Per-Crop Details

### Potato
- proxy: `127.0.0.1:5173/api`
- image: `ml/data/splits/potato/test/Early Blight/potato_Early_Blight_000006.jpg`
- ground truth: `Early Blight`
- predicted: `Early Blight`
- confidence: `0.999600` (high)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inf_ms=`243` | wall_ms=`251`
- response snippet:
  ```json
  {
    "crop_type": "potato",
    "predicted_class": "Early Blight",
    "confidence": 0.9996,
    "confidence_level": "high",
    "all_probabilities": {
      "Early Blight": 0.9996,
      "Healthy": 0.0003,
      "Late Blight": 0.0001
    },
    "treatment": "<see .json for full treatment>",
    "weather": {
      "available": false,
      "location_query": null,
      "temperature_c": null,
      "humidity_percent": null,
      "rainfall_mm_last3h": null,
      "condition": null,
      "wind_speed_ms": null,
      "context_note": null,
      "error": null
    },
    "model_used": "EfficientNetV2B0",
    "inference_ms": 243
  }
  ```

### Tomato
- proxy: `127.0.0.1:5173/api`
- image: `ml/data/splits/tomato/test/Bacterial Spot/tomato_Bacterial_Spot_000001.jpg`
- ground truth: `Bacterial Spot`
- predicted: `Bacterial Spot`
- confidence: `0.408500` (low)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inf_ms=`186` | wall_ms=`194`
- response snippet:
  ```json
  {
    "crop_type": "tomato",
    "predicted_class": "Bacterial Spot",
    "confidence": 0.4085,
    "confidence_level": "low",
    "all_probabilities": {
      "Bacterial Spot": 0.4085,
      "Early Blight": 0.0033,
      "Healthy": 0.278,
      "Late Blight": 0.007,
      "Leaf Mold": 0.0888,
      "Mosaic Virus": 0.0191,
      "Septoria Leaf Spot": 0.0514,
      "Target Spot": 0.0473,
      "Two Spotted Spider Mite": 0.0549,
      "Yellow Leaf Curl Virus": 0.0417
    },
    "treatment": "<see .json for full treatment>",
    "weather": {
      "available": false,
      "location_query": null,
      "temperature_c": null,
      "humidity_percent": null,
      "rainfall_mm_last3h": null,
      "condition": null,
      "wind_speed_ms": null,
      "context_note": null,
      "error": null
    },
    "model_used": "EfficientNetV2B0",
    "inference_ms": 186
  }
  ```

### Pepper
- proxy: `127.0.0.1:5173/api`
- image: `ml/data/splits/pepper/test/Bacterial Spot/pepper_Bacterial_Spot_000006.jpg`
- ground truth: `Bacterial Spot`
- predicted: `Healthy`
- confidence: `0.823900` (high)
- HTTP status: `200`
- prediction correct? `False`
- model: `EfficientNetV2B0` | inf_ms=`107` | wall_ms=`117`
- response snippet:
  ```json
  {
    "crop_type": "pepper",
    "predicted_class": "Healthy",
    "confidence": 0.8239,
    "confidence_level": "high",
    "all_probabilities": {
      "Bacterial Spot": 0.1761,
      "Healthy": 0.8239
    },
    "treatment": "<see .json for full treatment>",
    "weather": {
      "available": false,
      "location_query": null,
      "temperature_c": null,
      "humidity_percent": null,
      "rainfall_mm_last3h": null,
      "condition": null,
      "wind_speed_ms": null,
      "context_note": null,
      "error": null
    },
    "model_used": "EfficientNetV2B0",
    "inference_ms": 107
  }
  ```

### Rice
- proxy: `127.0.0.1:5173/api`
- image: `ml/data/splits/rice/test/Bacterial Blight/rice_Bacterial_Blight_000003.jpg`
- ground truth: `Bacterial Blight`
- predicted: `Bacterial Blight`
- confidence: `0.655300` (moderate)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inf_ms=`119` | wall_ms=`125`
- response snippet:
  ```json
  {
    "crop_type": "rice",
    "predicted_class": "Bacterial Blight",
    "confidence": 0.6553,
    "confidence_level": "moderate",
    "all_probabilities": {
      "Bacterial Blight": 0.6553,
      "Blast": 0.0209,
      "Brown Spot": 0.0058,
      "Tungro": 0.318
    },
    "treatment": "<see .json for full treatment>",
    "weather": {
      "available": false,
      "location_query": null,
      "temperature_c": null,
      "humidity_percent": null,
      "rainfall_mm_last3h": null,
      "condition": null,
      "wind_speed_ms": null,
      "context_note": null,
      "error": null
    },
    "model_used": "EfficientNetV2B0",
    "inference_ms": 119
  }
  ```
