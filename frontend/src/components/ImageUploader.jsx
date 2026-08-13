import React, { useCallback, useRef, useState } from 'react'

const MAX_MB = 10
const ALLOWED = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp'])

export default function ImageUploader({ file, preview, onChange, error }) {
  const inputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)

  const processFile = useCallback((f) => {
    if (!f) return
    if (!ALLOWED.has(f.type)) {
      onChange({ file: null, preview: null, error: 'Unsupported file type. Please upload a JPG, PNG, or WEBP image.' })
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      onChange({ file: null, preview: null, error: `File too large. Max ${MAX_MB} MB.` })
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      onChange({ file: f, preview: reader.result, error: null })
    }
    reader.onerror = () => {
      onChange({ file: null, preview: null, error: 'Could not read the image file.' })
    }
    reader.readAsDataURL(f)
  }, [onChange])

  const onFileInput = (e) => {
    const f = e.target.files?.[0]
    processFile(f)
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files?.[0]
    processFile(f)
  }

  const clear = () => {
    onChange({ file: null, preview: null, error: null })
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <div className="field-block">
      <label className="field-label">Step 2 — Upload a leaf image</label>

      {!preview ? (
        <div
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && inputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={`dropzone ${dragOver ? 'dragover' : ''}`}
        >
          <div className="drop-icon">🌿</div>
          <div className="drop-title">Click to select or drop a leaf image here</div>
          <div className="drop-hint">JPG, PNG, or WEBP • max {MAX_MB} MB</div>
        </div>
      ) : (
        <div className="preview-wrap">
          <img src={preview} alt="Selected leaf preview" className="preview-img" />
          <div className="preview-actions">
            <div className="preview-meta">
              <strong>{file?.name || 'Image'}</strong>
              <span>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : ''}</span>
            </div>
            <button type="button" onClick={clear} className="btn btn-ghost">Change image</button>
          </div>
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={onFileInput}
        className="hidden-input"
      />

      {(error || preview === undefined && preview !== null) && error && (
        <div className="error-box">{error}</div>
      )}
    </div>
  )
}
