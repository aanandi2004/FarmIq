import React from 'react'
import { CROP_INFO } from '../utils/format.js'

export default function CropSelector({ value, onChange, supported = {} }) {
  const crops = Object.entries(CROP_INFO)
  return (
    <div className="field-block">
      <label className="field-label">Step 1 — Select your crop</label>
      <div className="crop-grid" role="radiogroup" aria-label="Select crop">
        {crops.map(([key, info]) => {
          const selected = value === key
          const support = supported[key]
          const unavailable = support && support.status !== 'available'
          return (
            <button
              key={key}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={unavailable}
              onClick={() => onChange(key)}
              className={`crop-card ${selected ? 'selected' : ''} ${unavailable ? 'disabled' : ''}`}
              style={{ borderColor: selected ? info.accent : undefined }}
            >
              <div className="crop-emoji" aria-hidden>{info.emoji}</div>
              <div className="crop-name">{info.name}</div>
              <div className="crop-sub">
                {info.diseases.length} classes
                {unavailable && <span className="pill warn">model missing</span>}
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}
