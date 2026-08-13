"""
Pydantic schemas for FarmIQ API requests and responses.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


# ---------- Prediction ----------

class ConfidenceLevel(str):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"


class TreatmentInfo(BaseModel):
    disease: str = Field(..., description="Disease name exactly as predicted")
    crop: str = Field(..., description="Crop this treatment applies to")
    organic_treatment: List[str] = Field(
        default_factory=list,
        description="Non-chemical / organic management approaches (informational).",
    )
    chemical_control: List[str] = Field(
        default_factory=list,
        description="Chemical / pesticide options (informational, not dosage advice).",
    )
    prevention: List[str] = Field(
        default_factory=list,
        description="Cultural / preventive practices to reduce future risk.",
    )
    environmental_management: List[str] = Field(
        default_factory=list,
        description="Watering, spacing, humidity, crop-rotation recommendations.",
    )
    disclaimer: str = Field(
        default=(
            "This information is for general informational and educational "
            "purposes only and is NOT a substitute for professional advice "
            "from a qualified agronomist, crop-protection specialist, or "
            "local agricultural extension service. Always follow label "
            "instructions and local regulations before applying any product."
        ),
        description="Legal and safety disclaimer.",
    )


class WeatherInfo(BaseModel):
    available: bool = False
    location_query: Optional[str] = None
    temperature_c: Optional[float] = None
    humidity_percent: Optional[float] = None
    rainfall_mm_last3h: Optional[float] = None
    condition: Optional[str] = None
    wind_speed_ms: Optional[float] = None
    context_note: Optional[str] = Field(
        default=None,
        description="Disease-management note derived from weather (separate from ML prediction).",
    )
    error: Optional[str] = None


class PredictionResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "crop_type": "rice",
            "predicted_class": "Blast",
            "confidence": 0.9427,
            "confidence_level": "high",
            "all_probabilities": {"Blast": 0.9427, "Brown Spot": 0.0411,
                                  "Bacterial Blight": 0.011, "Tungro": 0.0052},
            "treatment": {
                "disease": "Blast",
                "crop": "rice",
                "organic_treatment": [
                    "Apply neem-based formulations as a foliar spray early in the morning.",
                ],
                "chemical_control": [
                    "Consider registered fungicides containing isoprothiolane or tricyclazole — "
                    "consult a qualified agronomist and follow label instructions.",
                ],
                "prevention": ["Use blast-resistant cultivars; avoid excessive nitrogen fertilization."],
                "environmental_management": ["Maintain proper plant spacing for airflow."],
            },
            "weather": {"available": True, "temperature_c": 27.4, "humidity_percent": 88,
                        "condition": "Rain", "context_note": "High humidity + rain favors blast. "
                                                              "Monitor field closely and improve airflow."},
        }
    })

    crop_type: str
    predicted_class: str
    confidence: float
    confidence_level: str
    all_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Softmax probability for every class in the crop-specific model.",
    )
    treatment: Optional[TreatmentInfo] = None
    weather: Optional[WeatherInfo] = None
    model_used: Optional[str] = None
    inference_ms: Optional[int] = None


# ---------- Health ----------

class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    version: str
    environment: str
    models_available: List[str] = Field(default_factory=list)
    models_missing: List[str] = Field(default_factory=list)
    weather_available: bool = False
