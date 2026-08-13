"""
Optional weather context using the OpenWeatherMap API.

Weather is strictly supplementary:
  - ML prediction NEVER uses weather data — the two are independent.
  - Weather data is used only to produce a contextual recommendation string
    that is passed back to the frontend alongside the ML prediction.
  - If the API key is missing, the network is down, or the remote responds
    with an error, this module returns WeatherInfo(available=False, error=...)
    and does NOT raise or block the prediction response.
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx

from .config import get_settings
from .schemas import WeatherInfo

logger = logging.getLogger(__name__)

# Map OpenWeather main weather IDs to simple disease-risk context.
# These are intentionally conservative, generic statements — NOT medical
# or crop-protection advice that would stand on its own.
_WEATHER_CONTEXT_RULES = [
    # (condition_keyword, temp_min, temp_max, humidity_min, note_for_all_crops)
    # High humidity / rain -> favors fungal and bacterial leaf diseases
    ({"rain", "drizzle", "thunderstorm"}, None, None, 80,
     "Rain + high humidity favor fungal and bacterial leaf diseases. "
     "Inspect the field frequently, keep canopy dry if possible, "
     "and maintain protective spray schedule if using one."),
    (None, None, None, 85,
     "Very high humidity favors disease development. Improve ventilation/airflow "
     "around plants and avoid evening overhead watering."),
    # Cool + wet -> late blight risk
    ({"rain", "drizzle"}, 5, 22, 80,
     "Cool, wet weather increases late-blight risk in potato/tomato. "
     "Monitor closely and consult extension if symptoms begin."),
    # Hot + dry -> spider mite / stress pests
    ({"clear", "clouds"}, 28, None, 40,
     "Hot, dry conditions favor spider mites and water-stress-related disorders. "
     "Ensure adequate irrigation and check leaf undersides for pests."),
    # Warm + humid -> general pressure
    (None, 24, 32, 75,
     "Warm, humid conditions increase general disease pressure. "
     "Scout crop regularly for leaf lesions and spot diseases."),
]


def _context_note(condition_main: str, temp_c: Optional[float],
                  humidity_pct: Optional[float], disease: str) -> Optional[str]:
    """Very small rule engine — intentionally generic, never overrides ML."""
    if not condition_main:
        return None
    cond = condition_main.lower()
    for conditions, tmin, tmax, hmin, note in _WEATHER_CONTEXT_RULES:
        if conditions and not any(c in cond for c in conditions):
            continue
        if tmin is not None and (temp_c is None or temp_c < tmin):
            continue
        if tmax is not None and (temp_c is None or temp_c > tmax):
            continue
        if hmin is not None and (humidity_pct is None or humidity_pct < hmin):
            continue
        return note
    return None


async def fetch_weather(location: Optional[str], disease: str = "") -> WeatherInfo:
    """
    Fetch weather data. Always returns a WeatherInfo; never raises.

    location can be:
      - a comma-separated "lat,lon" string (preferred)
      - a city name like "Lagos"
      - empty/None -> returns WeatherInfo(available=False)
    """
    settings = get_settings()
    key = (settings.openweather_api_key or "").strip()
    if not key or not location:
        return WeatherInfo(
            available=False,
            location_query=location,
            error=None if not location else "OpenWeather API key is not configured.",
        )

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"appid": key, "units": settings.openweather_units}
    if "," in location:
        try:
            lat_s, lon_s = [x.strip() for x in location.split(",", 1)]
            params["lat"] = float(lat_s)
            params["lon"] = float(lon_s)
        except (TypeError, ValueError) as ex:
            return WeatherInfo(available=False, location_query=location,
                               error=f"Invalid lat,lon format: {ex}")
    else:
        params["q"] = location

    try:
        timeout = httpx.Timeout(settings.openweather_timeout, connect=settings.openweather_timeout)
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url, params=params)
            if r.status_code != 200:
                msg = r.json().get("message", f"HTTP {r.status_code}") if "application/json" in r.headers.get("content-type", "") else f"HTTP {r.status_code}"
                logger.info("OpenWeather non-200: %s", msg)
                return WeatherInfo(available=False, location_query=location,
                                   error=f"Weather service error: {msg}")
            data = r.json()
    except Exception as ex:
        logger.info("OpenWeather unreachable: %s", ex)
        return WeatherInfo(available=False, location_query=location,
                           error=f"Weather service unreachable: {ex}")

    main = data.get("main") or {}
    temp_c = main.get("temp")
    humidity = main.get("humidity")

    conditions = data.get("weather") or []
    condition = conditions[0].get("main") if conditions else None
    condition_desc = conditions[0].get("description") if conditions else None
    wind = (data.get("wind") or {}).get("speed")

    rainfall = None
    rain_obj = data.get("rain") or {}
    if isinstance(rain_obj, dict):
        rainfall = rain_obj.get("3h") or rain_obj.get("1h")

    note = _context_note(condition or (condition_desc or ""), temp_c, humidity, disease)

    return WeatherInfo(
        available=True,
        location_query=location,
        temperature_c=round(float(temp_c), 1) if isinstance(temp_c, (int, float)) else None,
        humidity_percent=int(humidity) if isinstance(humidity, int) else humidity,
        rainfall_mm_last3h=round(float(rainfall), 2) if isinstance(rainfall, (int, float)) else None,
        condition=(condition or condition_desc),
        wind_speed_ms=round(float(wind), 2) if isinstance(wind, (int, float)) else None,
        context_note=note,
    )
