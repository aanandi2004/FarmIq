"""
FarmIQ backend configuration. Loads from environment variables and .env.
Uses Pydantic-settings so that deployment (Render/Vercel) can inject env vars.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "FarmIQ API"
    app_version: str = "1.0.0"
    environment: str = "development"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS — comma-separated list of allowed origins
    backend_cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # Model storage — location of .keras models and their metadata JSONs
    saved_models_dir: Path = BACKEND_ROOT / "saved_models"
    model_metadata_dir: Path = BACKEND_ROOT / "model_metadata"

    # Optional: HuggingFace Hub repo ID from which to auto-download missing models.
    # Format: "username/repo-name" (e.g. "alice/farmiq-models").
    # ENVIRONMENT VARIABLE ALIASES accepted (any one works):
    #   HUGGINGFACE_REPO_ID   → official, preferred
    #   HF_MODEL_REPO_ID     → historical internal name
    #   MODEL_REPO_ID        → matches root .env.example
    huggingface_repo_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "huggingface_repo_id",
            "HUGGINGFACE_REPO_ID",
            "HF_MODEL_REPO_ID",
            "hf_model_repo_id",
            "MODEL_REPO_ID",
        ),
    )

    # Authentication token for private HuggingFace repos. Any of these env var names works:
    #   HUGGINGFACE_TOKEN (standard HF naming)
    #   HF_TOKEN          (shorter, already used in inference.py comments)
    huggingface_token: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "huggingface_token",
            "HUGGINGFACE_TOKEN",
            "HF_TOKEN",
            "hf_token",
        ),
    )

    # DEPRECATED internal aliases — retained for backwards compat with the existing
    # inference.py `s.hf_model_repo_id` / `s.hf_token` references.
    @property
    def hf_model_repo_id(self) -> Optional[str]:
        return self.huggingface_repo_id

    @property
    def hf_token(self) -> Optional[str]:
        return self.huggingface_token

    # Confidence thresholds
    confidence_high: float = 0.80
    confidence_moderate: float = 0.60
    # below moderate -> "low"

    # OpenWeather (optional). If key is empty, weather is skipped gracefully.
    openweather_api_key: Optional[str] = None
    openweather_timeout: float = 3.0
    openweather_units: str = "metric"  # "metric" = Celsius, "imperial" = Fahrenheit

    # Supported crops — must match the prefix of saved model files
    supported_crops: List[str] = ["potato", "tomato", "pepper", "rice"]

    # Maximum image upload size (bytes). Default = 10 MB.
    max_image_bytes: int = 10 * 1024 * 1024

    @field_validator("backend_cors_origins", mode="before")
    @classmethod
    def _split_cors(cls, v):
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            return ",".join(v)
        return str(v)

    @property
    def cors_origins_list(self) -> List[str]:
        raw = (self.backend_cors_origins or "").strip()
        if not raw:
            return []
        return [o.strip() for o in raw.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
