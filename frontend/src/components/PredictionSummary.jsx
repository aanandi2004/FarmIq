import React from 'react'
import { confidenceColor, formatConfidence, CROP_INFO } from '../utils/format.js'

export default function PredictionSummary({ result }) {
  const level = confidenceColor(result.confidence_level)
  const crop = CROP_INFO[result.crop_type]
  return (
    <div className="summary-card">
      <div className="summary-head">
        <div className="summary-crop">
          <span className="crop-emoji big" aria-hidden>{crop?.emoji || '🌱'}</span>
          <div>
            <div className="small-label">Crop</div>
            <div className="large">{crop?.name || result.crop_type}</div>
          </div>
        </div>
        <div className="badge" style={{ background: level.bg, color: level.text, borderColor: level.border }}>
          <strong>{formatConfidence(result.confidence)}</strong>
          <span className="small">{level.label}</span>
        </div>
      </div>

      <div className="disease-row">
        <div className="small-label">Detected condition</div>
        <div className="disease-name">
          {result.predicted_class === 'Healthy' ? (
            <>✅ {result.predicted_class} — plant looks healthy</>
          ) : (
            <>⚠️ {result.predicted_class}</>
          )}
        </div>
      </div>

      <details className="prob-details">
        <summary>All class probabilities</summary>
        <div className="prob-grid">
          {Object.entries(result.all_probabilities || {})
            .sort((a, b) => b[1] - a[1])
            .map(([name, v]) => (
              <div key={name} className="prob-row">
                <div className="prob-name">{name}</div>
                <div className="prob-bar-wrap">
                  <div className="prob-bar" style={{ width: `${Math.max(1, v * 100)}%` }} />
                </div>
                <div className="prob-val">{formatConfidence(v)}</div>
              </div>
            ))}
        </div>
      </details>

      {result.model_used && (
        <div className="tiny-foot">
          Model: {result.model_used} • inference: {result.inference_ms} ms
        </div>
      )}
    </div>
  )
}
