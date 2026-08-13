# Real FastAPI /predict Inference Results

_No mocks, no stubs, no monkeypatch. Uses actual .keras models + real test images._

- Generated: `2026-08-13 16:42:06 UTC`
- sample_source: `row 0 of each crop's test.csv`
- mocked: `False`
- monkeypatched: `False`
- fastapi_test_client: `True`
- real_keras_models: `True`
- health_before_runs: `{'status': 'ok', 'app_name': 'FarmIQ API', 'version': '1.0.0', 'environment': 'development', 'models_available': ['potato', 'tomato', 'pepper', 'rice'], 'models_missing': [], 'weather_available': False}`

## Summary Table

| Crop | Image | Ground Truth | Predicted | Confidence | Level | HTTP | Correct | Model | Walltime (ms) | Inference (ms) |
|------|-------|--------------|-----------|-----------:|-------|-----:|:-------:|-------|--------------:|---------------:|
| potato | `ml/data/splits/potato/test/Early Blight/potato_Early_Blight_000006.jpg` | Early Blight | Early Blight | 0.9996 | high | 200 | YES | EfficientNetV2B0 | 6809 | 6803 |
| tomato | `ml/data/splits/tomato/test/Bacterial Spot/tomato_Bacterial_Spot_000001.jpg` | Bacterial Spot | Bacterial Spot | 0.4085 | low | 200 | YES | EfficientNetV2B0 | 1017 | 1012 |
| pepper | `ml/data/splits/pepper/test/Bacterial Spot/pepper_Bacterial_Spot_000006.jpg` | Bacterial Spot | Healthy | 0.8239 | high | 200 | NO | EfficientNetV2B0 | 970 | 968 |
| rice | `ml/data/splits/rice/test/Bacterial Blight/rice_Bacterial_Blight_000003.jpg` | Bacterial Blight | Bacterial Blight | 0.6553 | moderate | 200 | YES | EfficientNetV2B0 | 878 | 876 |

## Per-Crop Details

### Potato
- image: `ml/data/splits/potato/test/Early Blight/potato_Early_Blight_000006.jpg`
- ground truth: `Early Blight`
- predicted: `Early Blight`
- confidence: `0.999600` (high)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inference: `6803 ms` | wall: `6809 ms`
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
    "treatment": "<treatment KB present, see .json for full contents>",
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
    "inference_ms": 6803
  }
  ```

### Tomato
- image: `ml/data/splits/tomato/test/Bacterial Spot/tomato_Bacterial_Spot_000001.jpg`
- ground truth: `Bacterial Spot`
- predicted: `Bacterial Spot`
- confidence: `0.408500` (low)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inference: `1012 ms` | wall: `1017 ms`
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
    "treatment": "<treatment KB present, see .json for full contents>",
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
    "inference_ms": 1012
  }
  ```

### Pepper
- image: `ml/data/splits/pepper/test/Bacterial Spot/pepper_Bacterial_Spot_000006.jpg`
- ground truth: `Bacterial Spot`
- predicted: `Healthy`
- confidence: `0.823900` (high)
- HTTP status: `200`
- prediction correct? `False`
- model: `EfficientNetV2B0` | inference: `968 ms` | wall: `970 ms`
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
    "treatment": "<treatment KB present, see .json for full contents>",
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
    "inference_ms": 968
  }
  ```

### Rice
- image: `ml/data/splits/rice/test/Bacterial Blight/rice_Bacterial_Blight_000003.jpg`
- ground truth: `Bacterial Blight`
- predicted: `Bacterial Blight`
- confidence: `0.655300` (moderate)
- HTTP status: `200`
- prediction correct? `True`
- model: `EfficientNetV2B0` | inference: `876 ms` | wall: `878 ms`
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
    "treatment": "<treatment KB present, see .json for full contents>",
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
    "inference_ms": 876
  }
  ```

