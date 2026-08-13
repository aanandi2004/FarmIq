"""
FarmIQ FastAPI application.

Endpoints:
  GET  /          → API metadata (human-friendly)
  GET  /health    → Liveness + available models
  GET  /docs      → Swagger UI (auto)
  GET  /redoc     → ReDoc UI (auto)
  GET  /openapi.json → OpenAPI schema (auto)
  POST /predict   → Multipart: image (file), crop_type (form), optional location (form)
  GET  /crops     → List supported crops + their disease classes (if metadata available)
  GET  /treatments/{crop}/{disease} → Fetch treatment KB entry directly
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .inference import (
    ModelUnavailableError,
    available_crops_on_disk,
    load_model_for_crop,
    predict_from_image_bytes,
)
from .preprocessing import ImageValidationError
from .schemas import (
    HealthResponse,
    PredictionResponse,
    TreatmentInfo,
    WeatherInfo,
)
from .treatments import get_treatment
from .weather import fetch_weather


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("farmiq.api")


def create_app() -> FastAPI:
    settings = get_settings()

    # ------------------------------------------------------------------ #
    # App lifespan — run model download ONCE before accepting traffic,
    # then nothing on shutdown. Models are never overwritten once present.
    # ------------------------------------------------------------------ #
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = get_settings()
        try:
            from .model_storage import ensure_all_models
            report = ensure_all_models(
                repo_id=s.hf_model_repo_id,
                token=s.hf_token,
                supported_crops=s.supported_crops,
                saved_models_dir=s.saved_models_dir,
                model_metadata_dir=s.model_metadata_dir,
            )
            app.state.model_download_report = report
            logger.info("Startup model sync: %s", report.summary())
        except Exception as ex:
            logger.exception("Startup model sync failed (continuing): %s", ex)
            app.state.model_download_report = None
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
        description=(
            "FarmIQ — Crop Disease Detection API. Upload a leaf image + select the crop "
            "to get a real EfficientNet-based disease prediction, confidence, treatment "
            "information, and optional weather context.\n\n"
            "Disclaimer: Predictions and treatment information are informational decision "
            "support only. They are NOT a substitute for professional agronomic advice."
        ),
        contact={"name": "FarmIQ Maintainers"},
        license_info={"name": "MIT License", "identifier": "MIT"},
    )

    # CORS
    origins = settings.cors_origins_list
    if settings.environment.lower() == "development":
        # Be permissive in local dev
        origins = list(set(origins + [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # GET /
    # ------------------------------------------------------------------ #
    @app.get("/", summary="Landing / API metadata")
    async def root(request: Request, s: Settings = Depends(get_settings)):
        return {
            "name": s.app_name,
            "version": s.app_version,
            "environment": s.environment,
            "docs_url": f"{request.url}docs",
            "redoc_url": f"{request.url}redoc",
            "health_endpoint": f"{request.url}health",
            "predict_endpoint": f"{request.url}predict",
            "supported_crops": s.supported_crops,
            "disclaimer": (
                "FarmIQ provides informational decision support only. "
                "Not a substitute for professional agricultural advice."
            ),
        }

    # ------------------------------------------------------------------ #
    # GET /health
    # ------------------------------------------------------------------ #
    @app.get("/health", response_model=HealthResponse, summary="Service health check")
    async def health(request: Request, s: Settings = Depends(get_settings)):
        available, missing = available_crops_on_disk()
        weather_ok = bool((s.openweather_api_key or "").strip())
        report = getattr(request.app.state, "model_download_report", None)
        extras = {}
        if report is not None:
            extras = {
                "model_storage": {
                    "repo_id": report.repo_id,
                    "downloaded_files": report.downloaded_files,
                    "already_present": report.already_present,
                    "failed_files": report.failed_files,
                    "token_configured": report.token_configured,
                }
            }
        base = HealthResponse(
            status="ok",
            app_name=s.app_name,
            version=s.app_version,
            environment=s.environment,
            models_available=available,
            models_missing=missing,
            weather_available=weather_ok,
        )
        body = base.model_dump()
        body.update(extras)
        return body

    # ------------------------------------------------------------------ #
    # GET /crops
    # ------------------------------------------------------------------ #
    @app.get("/crops", summary="List supported crops + disease classes")
    async def list_crops(s: Settings = Depends(get_settings)):
        data = {}
        for crop in s.supported_crops:
            try:
                loaded = load_model_for_crop(crop)
                data[crop] = {
                    "status": "available",
                    "architecture": loaded.metadata.get("architecture"),
                    "input_size": loaded.metadata.get("input_size"),
                    "classes": loaded.metadata.get("classes", []),
                    "model_version": loaded.metadata.get("model_version"),
                }
            except ModelUnavailableError as ex:
                data[crop] = {"status": "unavailable", "reason": str(ex)}
            except Exception as ex:  # pragma: no cover
                logger.exception("unexpected error loading crop %s", crop)
                data[crop] = {"status": "error", "reason": str(ex)}
        return {"supported_crops": s.supported_crops, "crops": data}

    # ------------------------------------------------------------------ #
    # GET /treatments/{crop}/{disease}
    # ------------------------------------------------------------------ #
    @app.get("/treatments/{crop}/{disease}", response_model=Optional[TreatmentInfo],
             summary="Fetch treatment knowledge-base entry")
    async def get_treatment_endpoint(crop: str, disease: str):
        t = get_treatment(crop, disease)
        if t is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail="No treatment entry (empty crop/disease).")
        return t

    # ------------------------------------------------------------------ #
    # POST /predict
    # ------------------------------------------------------------------ #
    @app.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        summary="Predict crop disease from an uploaded image",
    )
    async def predict(
        image: UploadFile = File(..., description="Crop leaf image (JPG / PNG / WEBP, max 10 MB)."),
        crop_type: str = Form(..., description="One of: potato, tomato, pepper, rice."),
        location: Optional[str] = Form(
            default=None,
            description="Optional: 'lat,lon' (e.g. '6.5244,3.3792') or a city name. Used for weather context only.",
        ),
        s: Settings = Depends(get_settings),
    ):
        # 1) Validate crop
        crop_l = (crop_type or "").strip().lower()
        if crop_l not in s.supported_crops:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "msg": f"Invalid crop_type '{crop_type}'.",
                    "supported": s.supported_crops,
                },
            )

        # 2) Validate + read image
        if not image or not getattr(image, "filename", None):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No image file provided.",
            )
        try:
            raw_bytes = await image.read()
        except Exception as ex:
            logger.info("Failed to read uploaded image: %s", ex)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Could not read uploaded file.") from ex

        if len(raw_bytes) == 0:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail="Empty image file.")
        if len(raw_bytes) > s.max_image_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image too large ({len(raw_bytes)} bytes). Max is {s.max_image_bytes} bytes.",
            )

        # 3) Run inference
        try:
            pred = predict_from_image_bytes(raw_bytes, crop=crop_l)
        except ImageValidationError as ex:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail=f"Invalid image: {ex}") from ex
        except ModelUnavailableError as ex:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"Model unavailable for crop '{crop_l}': {ex}") from ex
        except Exception as ex:
            logger.exception("Inference error on crop=%s", crop_l)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail=f"Internal inference error: {ex}") from ex

        # 4) Treatment (sync — it's a tiny static dict lookup)
        treatment = get_treatment(crop_l, pred.predicted_class)

        # 5) Weather — optional, never blocks failure of prediction
        weather: WeatherInfo = WeatherInfo(available=False, location_query=location)
        if location:
            try:
                weather = await fetch_weather(location, disease=pred.predicted_class)
            except Exception as ex:  # pragma: no cover
                logger.info("Weather call failed gracefully: %s", ex)
                weather = WeatherInfo(available=False, location_query=location, error=str(ex))

        resp = PredictionResponse(
            crop_type=crop_l,
            predicted_class=pred.predicted_class,
            confidence=round(pred.confidence, 4),
            confidence_level=pred.confidence_level,
            all_probabilities={k: round(v, 4) for k, v in pred.class_probabilities.items()},
            treatment=treatment,
            weather=weather,
            model_used=pred.model_used,
            inference_ms=pred.inference_ms,
        )

        logger.info(
            "PREDICT ok crop=%s pred=%s conf=%.4f lvl=%s inf_ms=%d weather_ok=%s",
            resp.crop_type, resp.predicted_class, resp.confidence, resp.confidence_level,
            pred.inference_ms, weather.available,
        )
        return resp

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    s = get_settings()
    uvicorn.run("app.main:app", host=s.host, port=s.port,
                reload=(s.environment == "development"))
