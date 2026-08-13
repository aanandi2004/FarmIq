import React from 'react'

export default function Loading({ message = 'Analyzing image with FarmIQ AI…' }) {
  return (
    <div className="loading-wrap" role="status" aria-live="polite">
      <div className="spinner" aria-hidden />
      <div className="loading-message">{message}</div>
      <div className="loading-hint">
        Running crop-specific EfficientNet model • applying exact training preprocessing
      </div>
    </div>
  )
}
