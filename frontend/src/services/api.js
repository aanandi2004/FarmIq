// API client for FarmIQ backend.
// In dev, requests are proxied via /api -> backend (see vite.config.js).
// In production, VITE_API_BASE_URL points to the Render backend URL.

const getBaseUrl = () => {
  const raw = import.meta.env.VITE_API_BASE_URL
  if (!raw) return ''
  return raw.replace(/\/+$/, '')
}

const isDev = import.meta.env.DEV

const resolveUrl = (path) => {
  if (isDev) return `/api${path}`
  const base = getBaseUrl()
  return `${base}${path}`
}

async function request(url, { method = 'GET', body, headers = {}, signal } = {}) {
  const res = await fetch(url, {
    method,
    headers,
    body,
    signal,
  })

  let data = null
  try {
    data = await res.json()
  } catch {
    const text = await res.text().catch(() => '')
    data = { error: text || `HTTP ${res.status}` }
  }

  if (!res.ok) {
    const err = new Error(
      (data && (data.detail?.msg || data.detail || data.error)) ||
        `Request failed (${res.status})`,
    )
    err.status = res.status
    err.data = data
    throw err
  }
  return data
}

export async function getHealth(signal) {
  return request(resolveUrl('/health'), { signal })
}

export async function getCrops(signal) {
  const data = await request(resolveUrl('/crops'), { signal })
  return data?.crops || {}
}

export async function predictDisease({ image, crop_type, location, onProgress, signal }) {
  const form = new FormData()
  form.append('image', image)
  form.append('crop_type', crop_type)
  if (location) form.append('location', location)

  // fetch doesn't expose upload progress easily; this is just a stub hook.
  if (typeof onProgress === 'function') onProgress?.(0.1)
  return request(resolveUrl('/predict'), {
    method: 'POST',
    body: form,
    signal,
  })
}
