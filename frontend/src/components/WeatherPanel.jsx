import React from 'react'

export default function WeatherPanel({ weather }) {
  if (!weather) return null
  if (!weather.available) {
    return (
      <div className="section-card weather muted-card">
        <h3>Weather context</h3>
        <p className="muted">
          {weather.error
            ? `Weather unavailable — ${weather.error}`
            : 'Weather context is optional. Add a location in the upload form to include disease-relevant weather notes.'}
        </p>
      </div>
    )
  }
  return (
    <div className="section-card weather">
      <h3>🌤️ Weather context <span className="tag">Optional</span></h3>
      <div className="weather-grid">
        <div className="weather-stat">
          <div className="ws-label">Condition</div>
          <div className="ws-value">{weather.condition || '—'}</div>
        </div>
        <div className="weather-stat">
          <div className="ws-label">Temperature</div>
          <div className="ws-value">
            {weather.temperature_c != null ? `${weather.temperature_c} °C` : '—'}
          </div>
        </div>
        <div className="weather-stat">
          <div className="ws-label">Humidity</div>
          <div className="ws-value">
            {weather.humidity_percent != null ? `${weather.humidity_percent}%` : '—'}
          </div>
        </div>
        <div className="weather-stat">
          <div className="ws-label">Rainfall (3 h)</div>
          <div className="ws-value">
            {weather.rainfall_mm_last3h != null ? `${weather.rainfall_mm_last3h} mm` : '—'}
          </div>
        </div>
        {weather.wind_speed_ms != null && (
          <div className="weather-stat">
            <div className="ws-label">Wind</div>
            <div className="ws-value">{weather.wind_speed_ms} m/s</div>
          </div>
        )}
      </div>
      {weather.context_note && (
        <div className="weather-note">
          <strong>Context note (separate from ML prediction):</strong>
          <div>{weather.context_note}</div>
        </div>
      )}
    </div>
  )
}
