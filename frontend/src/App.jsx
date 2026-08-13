import React, { useEffect, useMemo, useState } from 'react'
import CropSelector from './components/CropSelector.jsx'
import ImageUploader from './components/ImageUploader.jsx'
import Loading from './components/Loading.jsx'
import Result from './components/Result.jsx'
import { getCrops, predictDisease } from './services/api.js'

const STAGE = Object.freeze({
  CROP: 'crop',
  IMAGE: 'image',
  ANALYZING: 'analyzing',
  RESULT: 'result',
  ERROR: 'error',
})

function App() {
  const [crop, setCrop] = useState('')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [imgError, setImgError] = useState(null)
  const [location, setLocation] = useState('')
  const [useLocation, setUseLocation] = useState(false)

  const [stage, setStage] = useState(STAGE.CROP)
  const [result, setResult] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')

  const [supported, setSupported] = useState({})
  const [loadingCrops, setLoadingCrops] = useState(true)

  useEffect(() => {
    let cancelled = false
    setLoadingCrops(true)
    getCrops()
      .then((c) => { if (!cancelled) setSupported(c) })
      .catch(() => { /* ignore — supported map stays empty → cards still clickable */ })
      .finally(() => { if (!cancelled) setLoadingCrops(false) })
    return () => { cancelled = true }
  }, [])

  const onImageChange = ({ file: f, preview: p, error }) => {
    setFile(f)
    setPreview(p)
    setImgError(error || null)
  }

  const canAnalyze = Boolean(crop && file && !imgError)

  const startOver = () => {
    setResult(null)
    setErrorMsg('')
    setStage(STAGE.CROP)
    setFile(null)
    setPreview(null)
    setImgError(null)
    setLocation('')
    setUseLocation(false)
  }

  const runPrediction = async (e) => {
    e?.preventDefault()
    if (!canAnalyze) return
    setStage(STAGE.ANALYZING)
    setErrorMsg('')
    try {
      const loc = useLocation ? location.trim() : ''
      const data = await predictDisease({
        image: file,
        crop_type: crop,
        location: loc,
      })
      setResult(data)
      setStage(STAGE.RESULT)
    } catch (err) {
      const msg = err.message || String(err)
      setErrorMsg(msg)
      setStage(STAGE.ERROR)
    }
  }

  // Progress stages vertically in the flow
  useEffect(() => {
    if (stage === STAGE.CROP && crop && !file) setStage(STAGE.IMAGE)
  }, [crop, file, stage])

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <div className="logo" aria-hidden>
            <svg viewBox="0 0 64 64" width="40" height="40">
              <defs>
                <linearGradient id="lg1" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stopColor="#16a34a"/>
                  <stop offset="1" stopColor="#166534"/>
                </linearGradient>
              </defs>
              <rect width="64" height="64" rx="14" fill="url(#lg1)"/>
              <path d="M32 12c-10 8-14 16-14 24 0 7 5 14 14 14s14-7 14-14c0-8-4-16-14-24z" fill="#bbf7d0"/>
              <path d="M32 22v20" stroke="#166534" strokeWidth="3" strokeLinecap="round"/>
            </svg>
          </div>
          <div>
            <h1>FarmIQ</h1>
            <p className="tagline">Real crop-disease detection with EfficientNet</p>
          </div>
        </div>
        <div className="header-meta">
          {loadingCrops ? (
            <span className="pill">Loading models…</span>
          ) : (
            <span className="pill ok">
              {Object.values(supported).filter(s => s?.status === 'available').length}/4 models available
            </span>
          )}
        </div>
      </header>

      <main className="app-main">
        <div className="hero">
          <h2>Upload a leaf photo. Get a real AI diagnosis.</h2>
          <p>
            FarmIQ runs a real crop-specific EfficientNet model trained on thousands of images.
            It returns the disease, its confidence, treatment information, and optional weather context.
          </p>
        </div>

        {stage === STAGE.RESULT ? (
          <Result result={result} imagePreview={preview} onStartOver={startOver} />
        ) : stage === STAGE.ANALYZING ? (
          <div className="section-card">
            <Loading />
          </div>
        ) : (
          <form className="section-card" onSubmit={runPrediction}>
            {errorMsg && <div className="error-box">❌ {errorMsg}</div>}

            <CropSelector value={crop} onChange={setCrop} supported={supported} />

            <ImageUploader
              file={file}
              preview={preview}
              error={imgError}
              onChange={onImageChange}
            />

            <div className="field-block">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={useLocation}
                  onChange={(e) => setUseLocation(e.target.checked)}
                />
                <span>Add weather context <em>(optional)</em></span>
              </label>
              {useLocation && (
                <input
                  type="text"
                  className="text-input"
                  placeholder="City name, or 'lat,lon' e.g. 6.5244, 3.3792"
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                />
              )}
            </div>

            <div className="actions">
              <button
                type="submit"
                className="btn btn-primary big"
                disabled={!canAnalyze || stage === STAGE.ANALYZING}
              >
                🔍 Analyze image
              </button>
              {(crop || file) && (
                <button type="button" className="btn btn-ghost" onClick={startOver}>
                  Reset
                </button>
              )}
            </div>

            <div className="footer-note">
              By analyzing, you agree that FarmIQ provides informational decision support only
              and is not a substitute for professional agricultural advice.
            </div>
          </form>
        )}
      </main>

      <footer className="app-footer">
        <div>Crops: Potato 🥔 · Tomato 🍅 · Pepper 🌶️ · Rice 🌾</div>
        <div>FarmIQ · EfficientNetV2 · FastAPI · React</div>
      </footer>
    </div>
  )
}

export default App
