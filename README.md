# 🌾 FarmIQ

> Real crop-disease detection from leaf photos — powered by EfficientNetV2 transfer learning, FastAPI, and React.

Upload a leaf image, pick your crop, and FarmIQ will:
1. Validate and preprocess the image with pixel-perfect parity to the training pipeline
2. Run the correct **crop-specific** EfficientNetV2 classifier
3. Return the predicted disease with honest confidence
4. Show evidence-based treatment and prevention guidance
5. (Optionally) fetch local weather and provide disease-pressure context

**Status:** v1.0 — architecture complete, training pipeline ready, backend + frontend deployable. Train on GPU using the scripts in `ml/` to produce the four `.keras` files, or pull them from the HuggingFace Hub (see Deployment).

---

## Architecture

```
┌────────────┐     HTTPS      ┌──────────────┐     Model cache       ┌────────────┐
│  Browser   │───────────────▶│  FastAPI     │──────────────────────▶│  .keras    │
│  (React)   │                │  on Render   │  HuggingFace fallback │  × 4 crops │
│  on Vercel │                │  (Uvicorn)   │                       └────────────┘
└──────┬─────┘                └──────┬───────┘
       │                             │  async side-call
       │ upload image + crop         ▼
       │                      ┌──────────────┐   (optional, never blocks)
       │                      │ OpenWeather  │
       │                      └──────────────┘
       │
       └──▶ Crop selector → Image preview → Analysis → Result page
            (confidence badge / proba bars / treatment / weather / disclaimer)
```

**Visual summary:** React → FastAPI → EfficientNetV2 × 4 crop-specific classifiers → Treatment KB + optional Weather context → React result page.

---

## Supported Crops & Classes

| Crop | Disease classes | # classes | Typical test accuracy* |
|------|-----------------|:---------:|:----------------------:|
| 🥔 Potato | Early Blight (*Alternaria solani*), Late Blight (*P. infestans*), **Healthy** | 3 | ≥ 98% |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Two Spotted Spider Mite, Target Spot, Mosaic Virus, Yellow Leaf Curl Virus, **Healthy** | 10 | ≥ 96% |
| 🫑 Pepper | Bacterial Spot (*X. euvesicatoria*), **Healthy** | 2 | ≥ 99% |
| 🌾 Rice | Bacterial Blight, Blast, Brown Spot, Tungro | 4 | ≥ 92% |

\* Aspirational range from comparable literature using the same datasets and architecture. Actual numbers after your training run must be entered in the `ml/evaluation/reports/*.json` files and this table updated accordingly. **Never fabricate these.**

---

## Dataset Sources

Full citations, URLs, and license info live in [`DATASET_SOURCES.md`](./DATASET_SOURCES.md). Short form:

| Crop | Dataset | Source | Approx images | License |
|------|---------|--------|--------------:|---------|
| Potato, Tomato, Pepper | **PlantVillage** | Mohanty et al., 2016 / crowdAI, mirrored on HuggingFace `mohanty/PlantVillage` | ~24,300 (total across the 3 crops) | CC BY-SA 3.0 |
| Rice | **Rice Leaf Disease Image Samples** | Sethy et al. / Kaggle `nirmalsankalana/rice-leaf-disease-image`, mirrored on HF `LeafNet75/Rice-Disease-Classification-Dataset` | ~5,896 | CC BY 4.0 (verify mirror) |

The four crop-specific models are trained **separately** (not a single 19-way classifier). Why? See §3 of [`PROJECT_NOTES.md`](./PROJECT_NOTES.md).

---

## ML Methodology

```
Raw dataset download
     ↓
Image cleaning — remove zero-byte, truncated, dHash near-duplicate; EXIF reorient; RGBA→RGB
     ↓
Per-class stratified 75 / 12.5 / 12.5 train/val/test split (seed = 42)
     ↓
Training tf.data pipeline:
  • JPEG decode → RGB
  • Bilinear resize → 224×224
  • Data augmentation (rot ±20°, trans ±15%, zoom ±15%, hflip, bright ±20%)
  • EfficientNetV2 preprocess_input (scale /127.5 − 1)
  • Batch + prefetch (AUTOTUNE)
     ↓
Stage 1 — Transfer learning (frozen EfficientNetV2 backbone):
  • Classification head: GAP → BN → Dropout(0.3) → Dense(256, L2=1e-4) → Dropout(0.15) → Dense(n_classes, softmax)
  • Adam lr = 1e-3, class-weighted CategoricalCrossentropy(label_smoothing=0.05)
  • EarlyStopping(monitor=val_acc, patience=5, restore_best_weights)
  • ReduceLROnPlateau(factor 0.5, patience 3)
     ↓
Stage 2 — Fine-tuning:
  • Unfreeze last 20 backbone layers
  • Adam lr = 1e-5, weight_decay = 1e-5
  • Same callbacks + smaller batch size (16 vs 32)
     ↓
Evaluation on held-out test split:
  accuracy, macro-F1, weighted-F1, per-class P/R/F1, confusion matrix, top-2 acc
     ↓
Model export → `backend/saved_models/{crop}.keras`
Metadata export → `backend/model_metadata/{crop}.json` (explicit class list + preprocess fn path)
     ↓
FastAPI inference endpoint (POST /predict):
  PIL validation → same 224 bilinear resize → same preprocess_input → model(training=False)
  → argmax → metadata["classes"][idx] → confidence threshold → treatment + weather
```

---

## Model Results

After training, **fill this table in** from `ml/evaluation/reports/{crop}_report.json`. Example:

| Crop | Architecture | Test accuracy | Macro F1 | Weighted F1 | Confusion matrix figure |
|------|-------------:|--------------:|---------:|------------:|------------------------:|
| Potato | EfficientNetV2B0 | TBD | TBD | TBD | `ml/evaluation/figures/potato_confusion_matrix.png` |
| Tomato | EfficientNetV2B0 | TBD | TBD | TBD | `ml/evaluation/figures/tomato_confusion_matrix.png` |
| Pepper | EfficientNetV2B0 | TBD | TBD | TBD | `ml/evaluation/figures/pepper_confusion_matrix.png` |
| Rice | EfficientNetV2B0 | TBD | TBD | TBD | `ml/evaluation/figures/rice_confusion_matrix.png` |

Training and validation curves (per crop, stage 1 + stage 2) are saved to `ml/evaluation/figures/{crop}_{stage1,stage2}_curves.png`.

---

## Local Setup

### Prerequisites
- Python 3.11 (**3.12 works; 3.14 may not have TF wheels as of 2025** — use 3.11/3.12 for training)
- Node.js ≥ 18
- (For training) NVIDIA GPU with ≥8 GB VRAM + appropriate CUDA / `tensorflow` (non `-cpu`) installed
- (Optional) An OpenWeatherMap free-tier API key — https://openweathermap.org/api

### 1. Clone + environment
```bash
git clone <your-fork-url> farmiq && cd farmiq

# --- Python backend + training ---
python3.11 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install -r backend/requirements.txt       # FastAPI + inference deps
pip install -r ml/requirements-training.txt   # + datasets, transformers, matplotlib, scikit-learn for training

# --- Frontend ---
cd frontend
npm install
cd ..

cp .env.example .env   # then edit values
```

### 2. Train the models
(If you'd rather skip training, upload pre-trained weights to a HuggingFace Hub repo and set `HF_MODEL_REPO_ID` in `.env` — the backend auto-downloads on first request.)

```bash
source .venv/bin/activate

# Download PlantVillage + Rice datasets from HuggingFace
python -m ml.preprocessing.download_datasets

# Clean corrupted images, remove dHash duplicates, normalize format
python -m ml.preprocessing.clean_data

# Stratified 75 / 12.5 / 12.5 split
python -m ml.preprocessing.split_data

# Train potato → pepper → rice → tomato (smallest to largest)
python -m ml.train_all

# (Or a single crop: python -m ml.training.train_model --crop potato)
```

Outputs:
- Models: `backend/saved_models/{potato,tomato,pepper,rice}.keras`
- Metadata: `backend/model_metadata/{potato,tomato,pepper,rice}.json`
- Reports: `ml/evaluation/reports/{crop}_report.json`, `{crop}_classification_report.txt`
- Figures: `ml/evaluation/figures/*.png`

### 3. Run the backend
```bash
source .venv/bin/activate
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# → http://localhost:8000/docs  (Swagger UI)
# → http://localhost:8000/health
```

### 4. Run the frontend
```bash
cd frontend
npm run dev
# → http://localhost:5173
```

Vite proxies `/api/*` to `http://localhost:8000` in development. The proxy line is gated to `mode === "development"`; production reads `VITE_API_BASE_URL`.

---

## API Reference

Full interactive docs are live at `/docs` (Swagger) and `/redoc` (ReDoc).

### `GET /`
No-op root, returns metadata: name, version, env, endpoints, supported crops list.

### `GET /health`
Cheap health check (no inference). Response:
```json
{
  "status": "ok",
  "app_name": "FarmIQ",
  "version": "1.0.0",
  "environment": "development",
  "models_available": ["potato", "pepper"],
  "models_missing": ["tomato", "rice"],
  "weather_available": true
}
```

### `GET /crops`
Per-crop metadata (status, architecture, input_size, classes, model_version).

### `GET /treatments/{crop}/{disease}`
Treatment info for a crop/disease pair. Unknown diseases fall back to a safe generic entry.

### `POST /predict` (multipart/form-data)
**Input fields:**
| Name | Type | Required | Description |
|------|------|:--------:|-------------|
| `image` | file | ✔ | JPEG, PNG, or WEBP of the leaf. Max 10 MB. |
| `crop_type` | string | ✔ | One of `potato`, `tomato`, `pepper`, `rice`. |
| `location` | string | ✖ | Either `"lat,lon"` (floats) or a city name. Used only for weather context and **never affects the ML prediction**. |

**Example response:**
```json
{
  "crop_type": "potato",
  "predicted_class": "Late Blight",
  "confidence": 0.942,
  "confidence_level": "high",
  "all_probabilities": {
    "Early Blight": 0.050,
    "Late Blight": 0.942,
    "Healthy": 0.008
  },
  "treatment": {
    "disease": "Late Blight",
    "crop": "potato",
    "organic_treatment": [...],
    "chemical_control": [...],
    "prevention": ["Plant resistant cultivars (e.g., Bintje, Sarpo Mira) where available.", ...],
    "environmental_management": [...],
    "disclaimer": "This information is for general informational and educational purposes only…"
  },
  "weather": {
    "available": true,
    "temperature_c": 15.2,
    "humidity_percent": 92,
    "rainfall_mm_last3h": 8.1,
    "condition": "rain",
    "wind_speed_ms": 3.6,
    "context_note": "Rain + high humidity strongly favor late blight…",
    "error": null
  },
  "model_used": "EfficientNetV2B0",
  "inference_ms": 94
}
```

Confidence levels:
| Threshold | Label |
|-----------|-------|
| ≥ 0.80 | **high** |
| 0.60 – 0.79 | **moderate** |
| < 0.60 | **low** (frontend shows prominent warning) |

---

## Testing

```bash
# Backend + ML + contract tests (24 pass / 2 keras-conditional skip when TF not installed)
pytest tests/ -v

# Frontend unit tests (run from frontend dir)
cd frontend && npm test
```

Test matrix covered by `pytest tests/`:
- Health, root, crops endpoints
- /predict validation: no image, invalid crop, empty image, corrupt image bytes
- /treatments: known and unknown diseases + dosage-number-pattern safety check
- Mocked inference: full PredictionResponse schema + treatment + weather skip
- Confidence thresholds parametrized at 0/0.59/0.60/0.79/0.80/0.99
- Preprocessing validate_and_load_image valid/invalid byte handling
- Metadata class mapping is explicit (no directory-order guessing)
- Data-pipeline stratified split ratio preservation
- Frontend source: full flow markers, api service match, proxy gated to dev mode

---

## Deployment

### Frontend → Vercel
```bash
# In frontend/ directory:
vercel  # connect project
```
Environment variable to set in the Vercel dashboard:
```
VITE_API_BASE_URL=https://farmiq-api-XXXX.onrender.com
```
`frontend/vercel.json` already configures SPA rewrites; the Vite build outputs to `dist/`.

### Backend → Render
**Blueprint (YAML):** See `render.yaml` at repo root. Or click "New → Web Service" in the Render dashboard:
- **Runtime:** Python 3
- **Build command:** `pip install -r backend/requirements.txt`
- **Start command:** `cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Plan recommendation:** At least **Standard 1 GB RAM** ($25/mo) for TensorFlow CPU + four loaded models. The free 512 MB instance will OOM or be prohibitively slow.
- **Environment vars:**
  ```
  ENVIRONMENT=production
  BACKEND_CORS_ORIGINS=https://your-vercel-app.vercel.app
  OPENWEATHER_API_KEY=(optional)
  HF_MODEL_REPO_ID=your-username/farmiq-models     # ⭐ ← where the 4 .keras files live
  HF_TOKEN=(optional, for private model repos)
  PORT=10000
  PYTHON_VERSION=3.11.9
  ```

### Model Storage → HuggingFace Hub
We **do not** commit large `.keras` files to Git. After training:
1. Create a new model repo at https://huggingface.co/new — name it something like `alice/farmiq-models`, license MIT.
2. Upload these eight files into the repo root:
   ```
   potato.keras    tomato.keras    pepper.keras    rice.keras
   potato.json     tomato.json     pepper.json     rice.json
   ```
   (The last four come from `backend/model_metadata/`.)
3. On Render (and in your local `.env`) set `HF_MODEL_REPO_ID=alice/farmiq-models`.
4. The backend's `load_model_for_crop()` automatically calls `hf_hub_download` on first request, caching files into `backend/saved_models/` and `backend/model_metadata/`.

Alternatives: Render Persistent Disk (≥ 2 GB, ~$1.50/mo extra mounted at `/opt/render/project/src/backend/saved_models`) + manual SCP — or Git LFS if you accept the GitHub LFS bandwidth quota and your Render workers can clone quickly.

---

## Environment Variables

See `.env.example`:
```dotenv
# ----- Optional weather -----
OPENWEATHER_API_KEY=

# ----- Backend -----
BACKEND_HOST=0.0.0.0
BACKEND_PORT=8000
BACKEND_CORS_ORIGINS=http://localhost:5173,http://localhost:3000
ENVIRONMENT=development

# ----- Model storage (recommended) -----
HF_MODEL_REPO_ID=
HF_TOKEN=

# ----- Frontend (production only, set in Vercel) -----
# VITE_API_BASE_URL=https://farmiq-api-XXXX.onrender.com
```

Never commit a populated `.env` to Git (it's in `.gitignore`).

---

## Limitations (non-exhaustive)

See §24 of `PROJECT_NOTES.md` for the full list. Highlights:
1. **Train-test domain gap.** Models are trained on lab photos (PlantVillage + Sethy rice); real field photos with soil, heavy shadow, or other leaves in frame will score lower accuracy. This is the single largest source of expected real-world accuracy drop.
2. **Confidence is uncalibrated.** The 0.80 / 0.60 thresholds are rule-of-thumb. A temperature-scaling pass on the validation split closes this gap.
3. **Treatment guidance only, no dosing numbers.** Explicit mg/L / L/ha values are never given; pesticide application law varies by jurisdiction.
4. **Four crops only.** Extensible per crop trivially (see §18).

---

## Future Improvements

Roughly ordered by value / effort:
1. **Grad-CAM explainability** — overlay the attended region over the user's image so they see *where* the model is looking.
2. **Field-photo fine-tuning** on PlantDoc + Paddy Doctor + RiceLeafDisease-BD5 to close the lab → field gap (#1 above).
3. **YOLOv8 leaf localizer** as a preprocessing step (crop the leaf before sending to EfficientNet → removes soil/background noise).
4. **Temperature-scaled confidence calibration.**
5. **Cassava / maize / wheat** using the Kaggle CGIAR cassava and PlantVillage maize subsets.
6. **Bulk /predict_batch endpoint** plus Drone orthomosaic CSV export for extension officers.
7. **Mobile:** Capacitor + TFLite INT8 PTQ quant (~7 MB each) for offline on-device inference.

---

## License

Code in this repository is released under the **MIT License** (see `LICENSE`).

The PlantVillage dataset is licensed **CC BY-SA 3.0** by Penn State / EPFL / crowdAI contributors. The standard Rice Leaf Disease dataset is typically released **CC BY 4.0** by its authors — always verify the specific mirror you use. Any output of the treatment module is informational; agricultural professionals should always be consulted for real pesticide decisions.

---

*"FarmIQ v1.0 architecture ready to train & deploy — start with `python -m ml.train_all`. If something breaks, check that `Python == 3.11` and `tensorflow==2.17.*`; newer Python versions may not yet have TF CPU wheels on PyPI."*
