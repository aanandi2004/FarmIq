import React from 'react'
import PredictionSummary from './PredictionSummary.jsx'
import TreatmentPanel from './TreatmentPanel.jsx'
import WeatherPanel from './WeatherPanel.jsx'
import { formatConfidence } from '../utils/format.js'

export default function Result({ result, imagePreview, onStartOver }) {
  return (
    <div className="result-wrap">
      <div className="result-grid">
        <div className="result-img-col">
          <div className="section-card">
            <h3>Uploaded image</h3>
            {imagePreview && (
              <img src={imagePreview} alt="Uploaded leaf" className="result-img" />
            )}
            <button type="button" onClick={onStartOver} className="btn btn-primary full">
              ↻ Analyze another image
            </button>
          </div>
        </div>
        <div className="result-info-col">
          <PredictionSummary result={result} />
          {result.confidence_level === 'low' && (
            <div className="warn-box">
              ⚠️ Model confidence is low ({formatConfidence(result.confidence)}).
              Consider taking a clearer close-up photo of the symptomatic area on a plain background,
              or consult an agricultural extension professional.
            </div>
          )}
          <TreatmentPanel treatment={result.treatment} />
          <WeatherPanel weather={result.weather} />
        </div>
      </div>
    </div>
  )
}
