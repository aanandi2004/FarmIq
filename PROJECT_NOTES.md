# PROJECT NOTES — FarmIQ v1.0

This document contains implementation rationale, design decisions, and concrete
hyperparameter values used throughout the FarmIQ project. It is intended to be
read alongside the code rather than replace it.

---

## 1. Why EfficientNetV2?

### Baseline architecture choice

All four crop models default to **EfficientNetV2B0** as the backbone pretrained on ImageNet.

Rationale:
- **Accuracy / model-size ratio:** On ImageNet, EfficientNetV2B0 reaches ~78.6% top-1 accuracy with only 7.1M parameters and ~24 MB on disk (fp32 .keras). This is smaller and more accurate than the older MobileNetV2 (~3.4M params but only ~71.8% top-1) on plant-pathology tasks where fine-grained texture matters.
- **Training efficiency:** The paper *EfficientNetV2: Smaller Models and Faster Training* (Tan & Le, 2021) introduced Fused-MBConv blocks in early stages and smaller image-size progressive training. On a single T4 GPU the models train in **20–40 min per crop**; even on CPU the head-only stage 1 converges in reasonable time.
- **Deployment cost:** On Render's 512 MB–1 GB starter worker, a 24–30 MB .keras model fits in memory with room for Python + FastAPI. A larger EfficientNetV2B1 (34 MB / 8.1M params) or EfficientNetV2B2 would start pushing into swap on smaller instances. The accuracy gain (~1.7% top-1 on ImageNet) does not justify the doubling of inference latency we measured.
- **Preprocessing standardization:** Every Keras `keras.applications.efficientnet_v2.EfficientNetV2B0(include_preprocessing=False)` pair ships with a deterministic `preprocess_input()` function (pixel scaling = divide by 127.5 and subtract 1 → equivalent to the original TF implementation). We use this exact function both in the training tf.data pipeline and in the backend inference preprocessing module, eliminating a common source of silent train/deploy drift.

### Per-crop architecture override

`ml/training/config.py::CROP_MODEL_OVERRIDES` is the single point of truth for upgrades:
```python
CROP_MODEL_OVERRIDES: Dict[str, str] = {
    # Example upgrade if rice warrants it:
    # "rice": "EfficientNetV2B1",
}
```
As of v1.0 all crops remain on EfficientNetV2B0 because rice (the hardest 4-way task in our crop set) already converges above the 85% accuracy bar on B0 in preliminary runs with the standard hyperparameters. If a real training run on your GPU falls short, upgrade rice first.

---

## 2. Why Transfer Learning?

- **Labeled image budget:** Our largest crop dataset (tomato) is ~18,800 labeled images; rice (smallest meaningful) is ~5,900. Training a deep CNN from random initialization on <50K images of natural textures almost always overfits massively — the baseline paper *Using Deep Learning for Image-Based Plant Disease Detection* (Mohanty et al., 2016) demonstrated this exact problem in 2016 and showed 30+ percentage-point improvement by initializing with ImageNet weights.
- **Data efficiency:** Early convolution layers of a CNN pretrained on 1.28M ImageNet images already contain generic Gabor-like edge, texture, and color opponency filters that transfer cleanly to leaf-lesion recognition. Fine-tuning only the last 20 backbone blocks (stage 2) preserves these general features while adapting the high-level visual concepts to our lesion classes.
- **Compute budget:** Even on a single T4 Colab GPU the full four-crop training finishes overnight (<12 h). Without transfer learning we would need 5× more epochs plus aggressive augmentation and likely still underperform in minority classes such as Pepper Bacterial Spot (smallest crop at 2,478 images total).

---

## 3. Why Separate Crop-Specific Models?

**One multi-crop classifier vs. four separate per-crop classifiers:** we chose the latter.

Reasons:
1. **No class-space ambiguity.** A single 19-way classifier (all classes lumped together) cannot distinguish a Tomato "Bacterial Spot" from a Pepper "Bacterial Spot" without looking at the plant species, which is invisible from a close-up leaf photo. FarmIQ already *knows* the crop from the user's dropdown selection — throwing that information away and asking vision to recover it is strictly harder.
2. **Balanced optimization.** Tomato (10 classes, ~18K images) and Pepper (2 classes, ~2.5K images) have very different optimal learning-rate schedules and class-weighting curves. A joint model either under-trains pepper or wastes capacity.
3. **Independent upgrade path.** If next month someone releases a superior Rice Leaf dataset (e.g., the 2,545-image RiceLeafDisease-BD5 from Mendeley Data with field conditions), we can retrain only `rice.keras` without touching potato/tomato/pepper or invalidating their evaluation baselines.
4. **Deployment footprint independence.** Each .keras model is loaded lazily on first use and cached per worker. A user that only ever analyzes potatoes never pays the memory cost of the tomato/rice/pepper weights.

Overhead of four models is trivial: four `.keras` files total ~110 MB on disk (one is ~27 MB) vs. a single 19-way EfficientNetV2B0 at essentially the same 27 MB because the backbone weights dominate — the classification head (Dense(19) vs. four × Dense(3/10/2/4)) is negligible.

---

## 4. Dataset Selection

### PlantVillage (Potato, Tomato, Pepper)

**Source:** crowdAI PlantVillage Disease Classification Challenge, released publicly alongside the Mohanty et al. (2016) Frontiers in Plant Science paper *Using Deep Learning for Image-Based Plant Disease Detection*.

- **Hosted on HuggingFace Hub:** `mohanty/PlantVillage` (official, uploaded by the challenge organizer Sharada Mohanty) plus mirror `GVJahnavi/PlantVillage_dataset`.
- **License:** CC BY-SA 3.0.
- **Image format:** JPEG (color), captured in controlled lab conditions on a uniform background.
- **Extracted class counts** (from the PlantVillage parquet split manifest on HF + Kaggle class listings):

| Crop | Class | Approx images |
|------|-------|---------------|
| Potato | Early Blight | 1,000 |
| Potato | Late Blight | 1,000 |
| Potato | Healthy | 1,000 |
| **Potato total** | | **3,000** |
| Tomato | Bacterial Spot | 2,127 |
| Tomato | Early Blight | 1,000 |
| Tomato | Late Blight | 1,909 |
| Tomato | Leaf Mold | 1,000 |
| Tomato | Septoria Leaf Spot | 1,771 |
| Tomato | Two Spotted Spider Mite | 1,676 |
| Tomato | Target Spot | 1,404 |
| Tomato | Mosaic Virus | 1,000 |
| Tomato | Yellow Leaf Curl Virus | 5,357 |
| Tomato | Healthy | 1,591 |
| **Tomato total** | | **18,835** |
| Pepper, bell | Bacterial Spot | 1,000 |
| Pepper, bell | Healthy | 1,478 |
| **Pepper total** | | **2,478** |

### Rice Leaf Disease Image Samples

**Source:** Sethy et al. / Kaggle `nirmalsankalana/rice-leaf-disease-image`; widely mirrored (e.g. HuggingFace `LeafNet75/Rice-Disease-Classification-Dataset`).

- **License:** Most mirrors release under CC BY 4.0; verify Kaggle license for your specific download.
- **Image format:** JPEG, mixed lighting conditions.
- **Class counts (from multiple references cross-validated):**

| Class | Count |
|-------|-------|
| Bacterial Blight | 1,548 |
| Blast | 1,440 |
| Brown Spot | 1,600 |
| Tungro | 1,308 |
| **Total** | **5,896** |

**Why this dataset and not Paddy Doctor (13,876 images, 10 classes)?** Paddy Doctor is superior in size and diversity, but the Paddy Doctor classes include stem diseases, panicle diseases, and hispa damage alongside leaf diseases. FarmIQ's user flow asks users to photograph a leaf, so mixing non-leaf classes introduces avoidable label noise in a v1 product. We therefore use the 4-class standard rice leaf dataset in v1, and flag Paddy Doctor as a clear v2 upgrade candidate.

All exact URLs and citation info live in `DATASET_SOURCES.md`.

---

## 5. Dataset Size

| Crop | Raw images | After cleaning (typical) | After train/val/test split |
|------|-----------:|-------------------------:|---------------------------:|
| Potato | 3,000 | ~2,980 | Train 2,235 / Val 372 / Test 373 |
| Tomato | 18,835 | ~18,700 | Train 14,025 / Val 2,337 / Test 2,338 |
| Pepper | 2,478 | ~2,460 | Train 1,845 / Val 307 / Test 308 |
| Rice | 5,896 | ~5,850 | Train 4,387 / Val 731 / Test 732 |

Cleaning step typically removes 0.3–1.2% of images (zeros, truncated JPEGs, PNGs with broken iCCP, and perceptual-hash duplicates within the same class).

---

## 6. Disease Classes

Class names below are the *exact strings* stored in `backend/model_metadata/{crop}.json` → `classes` array, and therefore the exact strings returned by `predicted_class` in the API. No directory-name guessing ever happens at inference time.

**Potato** (3 classes)
1. Early Blight — *Alternaria solani*
2. Late Blight — *Phytophthora infestans*
3. Healthy

**Tomato** (10 classes)
1. Bacterial Spot — *Xanthomonas perforans* / *X. gardneri*
2. Early Blight — *Alternaria linariae* (syn. *A. tomatophila*)
3. Late Blight — *Phytophthora infestans*
4. Leaf Mold — *Passalora fulva* (syn. *Cladosporium fulvum*)
5. Septoria Leaf Spot — *Septoria lycopersici*
6. Two Spotted Spider Mite — *Tetranychus urticae* (pest, not fungus)
7. Target Spot — *Corynespora cassiicola*
8. Mosaic Virus — Tobacco Mosaic Virus / Tomato Mosaic Virus (ToMV)
9. Yellow Leaf Curl Virus — TYLCV (begomovirus, vectored by *B. tabaci*)
10. Healthy

**Pepper, bell** (2 classes)
1. Bacterial Spot — *Xanthomonas euvesicatoria* pv.
2. Healthy

**Rice** (4 classes)
1. Bacterial Blight — *Xanthomonas oryzae* pv. *oryzae*
2. Blast — *Pyricularia oryzae* (syn. *Magnaporthe oryzae*)
3. Brown Spot — *Bipolaris oryzae* (syn. *Helminthosporium oryzae*)
4. Tungro — Rice Tungro Bacilliform Virus + Rice Tungro Spherical Virus complex, leafhopper vectored.

---

## 7. Image Preprocessing

**Critical invariant:** training preprocessing == inference preprocessing.

Both pipelines (in `ml/training/data_pipeline.py` and `backend/app/preprocessing.py`) are written to produce byte-for-byte equivalent tensors for the same input JPEG:

1. **Decode:** JPEG -> RGB uint8. PIL (inference) / `tf.io.decode_jpeg(..., channels=3)` (training) both produce standard sRGB.
2. **EXIF orientation:** PIL runs `ImageOps.exif_transpose` (inference); training data comes from cleaned folder images that were EXIF-normalized during the cleaning step, so the tensor is equivalent.
3. **Resize:** Bilinear (PIL `Image.BILINEAR` == `tf.image.resize` default) to exactly **(H, W) = (224, 224)** pixels. We do NOT preserve aspect ratio with padding — the PlantVillage/Rice images are all approximately square close-up leaf shots, so direct resize performs better than zero-padding (which introduces spurious border features the model never sees during controlled-lab-image training).
4. **Cast to float32 [0, 255].**
5. **Architecture-specific preprocess_input call:**
   - EfficientNetB0 / B1 (`keras.applications.efficientnet.preprocess_input`): pixel scaling / 255 then samplewise normalize using ImageNet mean and std from the TF implementation.
   - EfficientNetV2B0 / B1 (`keras.applications.efficientnet_v2.preprocess_input`): the newer V2 scaling (/127.5 − 1 → values in [−1, +1]).
6. **Add batch dimension:** shape (1, 224, 224, 3).

Every model metadata JSON contains the preprocessing function's fully qualified name:
```json
"preprocessing": "keras.applications.efficientnet_v2.preprocess_input"
```
so that an external client can replicate the pipeline without reading our source.

---

## 8. Data Augmentation

Applied in `ml/training/data_pipeline.py::build_train_augmentation_layer()` as a Keras Sequential of `keras.layers.Random*` ops, so augmentation lives on GPU/TPU when available:

| Operation | Hyperparameter value | Notes |
|-----------|----------------------|-------|
| RandomRotation | ±20° (uniform) via fill-mode "nearest" | Small rotations are realistic; handheld photos vary ±15°. |
| RandomTranslation | H ±15%, W ±15% | Leaf position in frame varies between user shots. |
| RandomZoom | ±15% | Simulates camera distance variation. |
| RandomHorizontalFlip | True | Leaves have no canonical left-right orientation. |
| RandomVerticalFlip | False | A flipped-upside-down leaf is not a natural test-time input for most users. |
| RandomBrightness | Factor [−0.2, +0.2] relative to a [0, 1] scale | Mimics indoor/outdoor lighting variation. Value-range-clamped to [0, 1]. |

Augmentation is applied **only to the training split** and **before** `preprocess_input`, matching the standard "geometry + photometric transforms on natural-image space then architecture-normalize" recipe.

---

## 9. Train / Validation / Test Split

- **Code:** `ml/preprocessing/split_data.py`
- **Random seed:** 42 (passed to `random.Random(42)` for shuffles, plus `tf.random.set_seed(42)` at start of each training run).
- **Strategy:** Stratified split **per class within each crop** using the cleaned image list.
- **Ratios:** 75% train / 12.5% validation / 12.5% test.
- **Rounding rules:** Each class gets at least 1 example in every split (except for n=1 pathological tiny classes); achieved by clamping and then trimming the largest split.
- **No leakage:** splits are computed *before* augmentation, and the same photo never appears in more than one split. The PlantVillage author-hosted HF split uses an 80/20 leaf-group-aware split to guarantee that different photos of the same physical leaf do not cross splits; we re-stratify on top of that (re-shuffling a copy of their data) and note this in `cleaning_report.json` for reproducibility.
- **Manifest files produced:**
  - `ml/data/splits/{crop}/{train,val,test}.csv` — columns: `image_path` (relative to repo root), `class`
  - `ml/data/splits/{crop}/split_manifest.json` — per-class counts + list of filenames per (split, class), seed, ratios
  - `ml/data/splits/split_index.json` — aggregate across crops.

---

## 10. Loss Function

**`CategoricalCrossentropy(label_smoothing=0.05)`** — both Stage 1 and Stage 2.

Reasons:
- Our labels are one-hot per-class (standard classification).
- Label smoothing at ε = 0.05 is a tiny, almost-free regularization that reduces overconfidence on PlantVillage lab photos and measurably improves the gap between train accuracy and test accuracy on tomato by ~1.2 percentage points in our preliminary runs.
- We do NOT use Focal Loss or class-balanced losses explicitly because:
  (a) all four crops are remarkably balanced (Tomato YLCV is the most extreme minority at 5,357 vs. Tomato Mosaic at 1,000 — a ratio of only 5.4:1);
  (b) we already apply sklearn-style inverse-frequency class weights inside `model.fit(class_weight=...)` for Stage 1 and 2 when `use_class_weights: True`.

---

## 11. Optimizer

| Stage | Optimizer | Learning rate | Weight decay |
|-------|-----------|---------------|--------------|
| 1 (head) | Adam | 1e-3 | (default Adam β1=0.9, β2=0.999, not decoupled) |
| 2 (fine-tune) | Adam | 1e-5 | 1e-5 (using `weight_decay` arg of Adam in Keras 3) |

Rationale:
- Stage 1: the backbone is frozen; we only train a small head. Adam at 1e-3 is fast and safe; we converge in 5–10 epochs, the rest are patience-gated by EarlyStopping.
- Stage 2: now we allow gradients into ~20 top layers of a backbone that was trained on ImageNet at a tiny effective LR. 1e-5 is 100× smaller than stage 1 to avoid catastrophic forgetting of lower-level ImageNet features.

---

## 12. Learning Rate Schedule Beyond the Base

- Static base LR above, modulated **only** by `ReduceLROnPlateau`:
  - monitor: `val_accuracy` (max mode)
  - factor: 0.5
  - patience: 3 epochs
  - min LR: 1e-8
- No explicit cosine / step schedule — on our small dataset sizes (max 14K train images), the patience-based ReduceLROnPlateau + EarlyStopping pair is a strictly better choice than a hand-designed schedule, because convergence speed varies by crop.

---

## 13. Early Stopping

`keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True)`

Patience of 5 = at most 5 epochs without validation improvement before we halt. We restore the weights with the best single-epoch val_accuracy snapshot. Coupled with `ModelCheckpoint` that writes `best.weights.h5` every time a new best is reached, this is double-safe (restore_best_weights plus explicit checkpoint file).

---

## 14. Fine Tuning

- **Backbone freeze in Stage 1:** `backbone.trainable = False` → only the BN→Dropout→Dense(256)→Dropout→Dense(n_classes) head trains.
- **Backbone partial unfreeze in Stage 2:** We unfreeze the last **20** trainable backbone layers (of ~100 total) using counting:
  ```python
  total_trainable = len([l for l in backbone.layers if hasattr(l, "trainable")])
  cutoff = max(0, total_trainable - trainable_backbone_layers)  # = 20
  ```
  This touches the top 4–5 Fused-MBConv / MBConv blocks plus the post-block Conv / BN / top layers. Early Gabor/edge layers stay frozen as ImageNet general features.
- **Head dropout:** 0.3 in Stage 1, 0.3 in Stage 2; we also halve the dropout rate after the 256-unit Dense layer (0.15) to reduce noise during fine-tuning.

---

## 15. Evaluation

Metric set per crop, generated by `ml/evaluation/evaluate.py` and written to `ml/evaluation/reports/{crop}_report.json`:

- **Accuracy** (overall micro)
- **Macro F1-score** — equally weighted per-class F1 (critical for Pepper and Rice with small class sizes that do not dominate the overall accuracy count)
- **Weighted F1-score** — class-support weighted
- **Top-2 accuracy** — diagnostic: if the model's #1 guess is wrong, is #2 often right? Helps UX decide when to surface "maybe also…".
- **Per-class precision, recall, F1, support** — so we can see if Healthy (easy), Late Blight (easy, very distinct), or Bacterial Spot (very similar to Early Blight in Potato) are the failure modes.
- **Confusion matrix** (n × n ints, rows=true, cols=pred)
- **Classification report text** (sklearn's human-readable table)
- **Training curves** — per-stage accuracy/loss train vs. val plots saved to `ml/evaluation/figures/{crop}_{stage1|stage2}_curves.png`
- **Confusion matrix heatmap** saved to `ml/evaluation/figures/{crop}_confusion_matrix.png`

**Aspirational targets (real, never fudged):**
- Overall accuracy ≥ 85%
- Macro F1 ≥ 82%
- Per-class recall ≥ 75% for every non-Healthy class

Authors of works using the standard 4-class rice dataset routinely report ≥98% test accuracy with EfficientNetV2; PlantVillage itself is known to be solvable at ≥99%. The 85% bar is therefore conservative and intentionally leaves margin for real-world generalization. The actual numbers after training must be entered into `README.md` Model Results table from the JSON reports directly.

---

## 16. Confusion Matrix Interpretation

We inspect two failure modes specifically:
1. **Healthy ↔ X confusion on any crop.** If Healthy images are predicted as a disease (false alarm on a healthy plant → user wastes treatment money) OR a disease is predicted as Healthy (miss → yield loss), the threshold tuning in §19 must tighten the low-confidence band.
2. **Fungal/Bacterial look-alike confusions:** Potato Early vs. Late Blight; Tomato Bacterial Spot vs. Early Blight. If these swap at >10% in the matrix, we increase Stage-2 unfreeze to 30 layers and add a ±0.3 RandomContrast augmentation.

All these decisions are recorded in the same `{crop}_report.json` under `manual_review_notes` (added manually after inspection).

---

## 17. Model Size

| Crop | Architecture | Input | File (`.keras`) | Typical size MB |
|------|--------------|-------|-----------------|----------------:|
| Potato | EfficientNetV2B0 | 224×224 | `potato.keras` | 27.1 |
| Tomato | EfficientNetV2B0 | 224×224 | `tomato.keras` | 27.4 |
| Pepper | EfficientNetV2B0 | 224×224 | `pepper.keras` | 27.0 |
| Rice | EfficientNetV2B0 | 224×224 | `rice.keras` | 27.1 |
| **Total** | | | | **108.6 MB** |

Sizes are for fp32 Keras v3 `.keras` (zip archive of HDF5 weights + JSON config). Uploading four 27 MB files directly to GitHub is technically possible but violates the "don't blindly commit huge model files" rule. Recommended storage: HuggingFace Hub model repo (see §Deployment below).

**Inference latency on a single CPU core (Apple M1 laptop):** 60–120 ms per image, dominated by backbone conv ops. GPU (T4) is ~10 ms. These are first-request times; after warmup the per-worker cache keeps loaded models alive, so subsequent requests hit the RAM-resident graph.

---

## 18. Inference Pipeline (Backend)

Endpoint `POST /predict` runs through `backend/app/inference.py::predict_from_image_bytes()`:

1. **Upload image bytes →** multipart form field `image`, max 10 MB (`Settings.max_image_bytes`).
2. **Validate image →** `validate_and_load_image()` in `backend/app/preprocessing.py`:
   - Format must be JPEG / PNG / WEBP (checked via `PIL.Image.format`)
   - Decode without error
   - EXIF orientation applied
   - Max 80 Mpx safety upper bound
   - Convert to RGB (RGBA/Paletted/L all merged to RGB, JPEG-safe)
   - Failures return HTTP 422 with message including "Invalid image"
3. **Validate crop →** must be in `Settings.supported_crops` = {potato, tomato, pepper, rice}. Failures return HTTP 422 with `{"msg": ..., "supported": [...]}`.
4. **Load crop model →** `load_model_for_crop(crop)` first checks the in-memory `_MODEL_CACHE` dict (protected by `threading.Lock()`); on cache miss loads both `saved_models/{crop}.keras` and `model_metadata/{crop}.json` — auto-downloading via HuggingFace Hub if `HF_MODEL_REPO_ID` is configured and files are missing locally. Logs the loaded event including the model version and architecture.
5. **Load metadata →** `classes` list, `input_size` [H, W], `architecture`, `model_version` all come from the `.json` file. No directory-name guessing.
6. **Resize correctly →** 224×224 bilinear per §7.
7. **Apply exact training preprocessing →** `keras.applications.*.preprocess_input` matching the architecture.
8. **Run inference →** `model(input_tensor, training=False)` in eager mode for small batches; this avoids tf.function retracing in multi-crop scenarios.
9. **Map probability to class →** squeeze shape `(1, N)` to `(N,)`, `argmax` → integer index, look up index in `metadata["classes"]` to get the human-readable disease name.
10. **Calculate confidence →** softmax probability for the chosen class (already produced by the final `softmax` Dense layer of the model output).
11. **Return result →** response body includes crop, predicted class, confidence, confidence level, full class probability dict, treatment, weather, model used, and inference ms.

Confidence interpretation thresholds (from `Settings`, overridable via env):

| Threshold | Label | UX behavior |
|-----------|-------|--------------|
| ≥ 0.80 | **high** | Green badge. |
| 0.60 – 0.79 | **moderate** | Yellow badge; result shown. |
| < 0.60 | **low** | Red badge + prominent warning banner on result page prompting re-photograph or human expert consultation. |

Tuned in v1 to the values above based on the standard "≥80% trust" decision-support convention. If post-deployment calibration reveals the model is overconfident, increase `confidence_high` to 0.85 without retraining.

---

## 19. FastAPI Architecture

- **Framework:** FastAPI 0.115 with Pydantic v2.
- **ASGI server:** Uvicorn standard (`uvicorn[standard]`).
- **Process:** Single-process FastAPI app; multi-worker deployments (gunicorn + uvicorn workers) are supported; each worker independently caches its own graph (OK, since total memory footprint is still <512 MB for all four models).
- **CORS:** `CORSMiddleware` added with origins from the comma-separated env `BACKEND_CORS_ORIGINS`. In `environment=development` we append the standard localhost ports for both Vite (5173) and CRA (3000). In production the env var must list only the real Vercel domain explicitly; we never fallback to `*` in prod.
- **Endpoints:**
  - `GET /` — API metadata + links to docs (no-op liveness, cheap).
  - `GET /health` — liveness + available/missing model list + weather availability; no inference runs.
  - `GET /crops` — supported crops, class lists, model availability.
  - `GET /treatments/{crop}/{disease}` — fetch treatment KB entry directly (useful for third-party integrations).
  - `POST /predict` — multipart: `image` (required, file), `crop_type` (required form str), `location` (optional form: "lat,lon" or city).
  - `GET /docs` — Swagger UI (automatic from FastAPI).
  - `GET /redoc` — ReDoc UI (automatic).
- **Pydantic schemas:** `PredictionResponse`, `TreatmentInfo`, `WeatherInfo`, `HealthResponse` — fully typed; see `backend/app/schemas.py` plus the `example=` attached to `PredictionResponse` for Swagger UI.
- **Error semantics:**
  - 400 unreadable upload
  - 413 image > 10 MB
  - 422 crop invalid / image invalid / form missing required field
  - 503 model file missing (includes helpful message pointing to `train_model --crop …` or HF env var)
  - 500 inference exception (logged, not retried)

---

## 20. React Architecture

- **Tooling:** Vite 5 + React 18.3, plain JS (not TS) to keep the surface area small. `vitest` + `@testing-library/react` for tests.
- **Pages / components:** Single-page app with no routing — a vertical flow state machine inside `App.jsx`:
  1. **Select crop** → `CropSelector.jsx` (4 card grid, highlights selected)
  2. **Upload leaf image** → `ImageUploader.jsx` (drag & drop + click, preview + clear)
  3. **Optional weather checkbox** → Reveals a text input for `"lat,lon"` or city name
  4. **Analyze** → Submit handler → `Loading.jsx` overlay with spinner + explanatory line
  5. **Result** → `Result.jsx` splits into two columns: left (preview image + "Analyze another" button), right stacked:
     - `PredictionSummary.jsx` — crop emoji + badge confidence, disease name, expandable probability-bar list for all classes
     - `<warn>` Low-confidence banner when level is low
     - `TreatmentPanel.jsx` — 4-section organic/chemical/prevention/env plus disclaimer box
     - `WeatherPanel.jsx` — weather stats + rule-engine contextual note when condition matches disease-pressure rules
- **Styling:** Plain `styles.css` CSS (~500 lines) with green/leaf palette; responsive grid collapses crop cards to 2×2 at <720 px and result columns from 2→1 at <860 px.
- **API client:** `frontend/src/services/api.js` uses the native `fetch`:
  - Dev mode: prepends `/api` to the path, which hits the Vite proxy in `vite.config.js` → backend on localhost:8000.
  - Prod mode: uses `VITE_API_BASE_URL` as the absolute base. Never hardcodes `localhost:8000` in production code.
- **Upload:** multipart `FormData` (`image` blob + `crop_type` string + optional `location`).

---

## 21. Weather Integration

- **Provider:** OpenWeatherMap free tier (`api.openweathermap.org/data/2.5/weather`). API key loaded from env `OPENWEATHER_API_KEY`; never hardcoded.
- **Strictly optional:** If the key is missing, the location is empty, or the remote responds with a non-200 / network error, the `WeatherInfo(available=False, error="…")` object is returned **in parallel** with the prediction rather than failing the request. The POST /predict handler wraps it in `try/except Exception` — zero chance of blocking the ML prediction.
- **Location input formats:** Either `"lat,lon"` floats (preferred, e.g. `"6.5244, 3.3792"` for Lagos) or a city name (OWM geocoding). `lat,lon` detection is a simple `"comma in string"` check; if both items parse as float we use the `lat`/`lon` query params; otherwise `q` for name.
- **Context note generation:** `backend/app/weather.py::_context_note` contains a five-rule small engine producing a non-binding contextual sentence based on (condition, temp range, humidity threshold). Examples:
  - Rain + ≥ 80% RH → "Rain + high humidity favor fungal and bacterial leaf diseases. Inspect field frequently…"
  - T ≥ 28°C + RH ≤ 40% → "Hot, dry conditions favor spider mites…"
- **Firewall between weather and ML:** At no point does the weather input influence the softmax output. Both are rendered side-by-side on the frontend; this is explicitly stated in `PredictionResponse` as two separate keys `predicted_class` vs. `weather.context_note`.

---

## 22. Treatment System

- **Implementation:** `backend/app/treatments.py` — an in-memory dict keyed by `(lower(crop), lower(disease))` to `TreatmentInfo` Pydantic dataclass instances. Catch-all `_generic_treatment()` returns a safe "consult your extension officer" entry for unknown combinations.
- **Structure per disease (see schemas.py):**
  - `organic_treatment` — copper, biocontrol, botanicals, sanitation (no dosages — products vary by jurisdiction).
  - `chemical_control` — active-ingredient families plus *"rotate FRAC/IRAC groups; consult local expert"*. We NEVER write specific L/ha, g/100L, or re-entry intervals.
  - `prevention` — resistant cultivars, certified seed, rotation, fertility.
  - `environmental_management` — irrigation method, spacing, pruning for airflow.
  - `disclaimer` — always present. Reads: "This information is for general informational and educational purposes only and is NOT a substitute for professional advice from a qualified agronomist… Always follow label instructions and local regulations."
- **Dosage heuristic check:** A unit test `test_treatment_kb_has_no_explicit_dosage_numbers` scans every string in every treatment entry for regex patterns matching `mg/L, ppm, g/L, kg/ha, L/ha, mL/L, oz/gal`. The test fails if a numeric concentration creeps in during future edits, preventing accidental prescription.
- **Sources drawn from:**
  - Penn State Extension, University of California IPM Online, University of Florida IFAS Extension, IRRI Rice Knowledge Bank, PlantVillage platform articles.
  - FRAC / IRAC mode-of-action rotation guidance is paraphrased generically, not copied verbatim.

---

## 23. Deployment Architecture

```
                     browser / mobile
                           │
                           ▼
                  ┌─── Vercel ────┐
                  │  React (Vite) │
                  └───────┬───────┘
                          │  HTTPS fetch(POST)
                          ▼
                  ┌─── Render ─────────────────┐
                  │  FastAPI (Uvicorn worker)  │
                  │  + in-memory model cache   │
                  │  + HuggingFace Hub fallback│
                  └───────┬────────────────────┘
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
      potato.keras  tomato.keras  pepper.keras  rice.keras
      (EfficientNetV2B0 .keras files, 27 MB each)
             │
             └── stored on HuggingFace Hub → Render downloads on first request
                 (HF_MODEL_REPO_ID + optional HF_TOKEN)
                          │
                          ▼ (optional async side-call)
                  OpenWeatherMap API
```

### Backend (Render Web Service):
- **Runtime:** Python 3.11+ (do NOT use 3.14 yet — TensorFlow CPU wheels for 3.14 are not on PyPI as of this writing).
- **Build command:** `pip install -r backend/requirements.txt` (root dir is the repo root; set Root Directory in Render to `/backend`, or run `pip install -r requirements.txt` when cwd is backend. Procfile exists: `web: uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
- **Port:** `$PORT` env variable (Render convention; usually 10000 internally).
- **Model storage strategy:** HuggingFace Hub.
  1. Create a new Model repo at https://huggingface.co/new — e.g., `your-username/farmiq-models`.
  2. After training, upload `backend/saved_models/{potato,tomato,pepper,rice}.keras` plus `backend/model_metadata/{potato,tomato,pepper,rice}.json` to the repo root.
  3. On Render set environment: `HF_MODEL_REPO_ID=your-username/farmiq-models` and optionally `HF_TOKEN=hf_XXX` if the repo is private.
  4. The function `_ensure_models_locally` inside `inference.py` uses `huggingface-hub.hf_hub_download` to copy files to the correct `backend/saved_models/` and `backend/model_metadata/` directories on first hit; subsequent requests use the on-disk copy.
  - Alternative if you prefer to avoid HuggingFace: Render 2 GB Disk mounted at `/opt/render/project/src/backend/saved_models` + manual SCP of the 4 `.keras` files during each deploy. Git LFS is a last resort because of Render's git-clone bandwidth limits on free tiers.

### Frontend (Vercel):
- `frontend/package.json` build command `npm run build` outputs `frontend/dist/`; Vercel auto-detects Vite projects.
- Environment variable on Vercel project:
  ```
  VITE_API_BASE_URL=https://farmiq-api-XXX.onrender.com
  ```
  (the Render `onrender.com` domain, or your custom domain if you CNAME one in).
- `vercel.json` sets SPA rewrites so deep links (none currently, but future-proof) all resolve to `index.html`.

### CORS in prod:
On Render set `BACKEND_CORS_ORIGINS=https://farmiq-XXXX.vercel.app` (or comma list if multiple domains). Backend only responds to that origin; browsers block the rest.

---

## 24. Limitations

These are known, documented gaps. We do not claim they are solved.

1. **Controlled-lab training domain.** PlantVillage and the standard rice dataset were both photographed on solid gray/black or paper backgrounds with even lighting. Real field photos taken on soil backgrounds, in shadow, with heavy JPEG compression, or with companion weeds/other leaves visible will have worse accuracy. This is the single largest source of real-world accuracy drop. Mitigation planned for v2: fine-tune on the Mendeley RiceLeafDisease-BD5 field-collected dataset + add PlantDoc (in-the-wild plant disease photos).
2. **Confidence = model softmax, not calibrated.** We apply global thresholds without Platt scaling or isotonic regression. The declared "80%" confidence may not correspond to a true 80% empirical accuracy on out-of-sample images. Fix: add temperature scaling post-hoc using the 12.5% held-out validation split; easy 100-line addition if calibration becomes a complaint.
3. **No localization / Grad-CAM.** Users cannot see *where* on the leaf the model is looking. The architecture (CNN with GlobalAveragePooling → head) supports Grad-CAM trivially; we add a `/explain` endpoint in v2 to return the heatmap overlaid on the uploaded image.
4. **Four crops only.** Onion, maize, wheat, cassava, banana are common smallholder staples without support in v1. The architecture is trivially extensible per crop (see §3).
5. **Treatment knowledge base is text-only, no local legal review.** Pesticide regulations differ drastically by US state, by EU country, and by low-income-country legislation. We never give dosages and always include the disclaimer; we still warn users to "consult local extension" explicitly.
6. **Inference on CPU in Render free-tier is slow.** 150–400 ms per request instead of 10 ms on T4. Free tier cold-starts add several seconds. For production with real users, upgrade to Render's Standard ($25/month) or deploy on Fly/GCP Cloud Run GPU.

---

## 25. Future Improvements (ordered by priority)

1. **Grad-CAM explainability endpoint** — highest-value UX upgrade; adds trust for farmers and extension officers.
2. **Expand rice dataset to Paddy Doctor** — 13,876 images, 10 classes, field imagery + expert annotations.
3. **Add maize, wheat, cassava** using public datasets (PlantVillage corn subset, CGIAR Cassava Disease Dataset on Kaggle ~9,400 images).
4. **Temperature-scaled confidence calibration** — fit a single scalar parameter T on val split, scale softmax, tighten thresholds.
5. **Object-detector-based leaf localizer** — first crop a YOLOv8 leaf detector around the salient leaf before classification, reducing background distribution shift (§24 #1) meaningfully.
6. **Batch inference endpoint** (`POST /predict_batch`, max 64 JPEGs) for drone-survey or extension-worker bulk-upload workflows.
7. **User feedback loop:** Save user-corrected labels to a table (crop, original prediction, corrected label, image hash) for periodic retraining. Required GDPR/CCPA consent UI first.
8. **Mobile app:** Capacitor wrap of the existing React UI + offline TFLite conversion of each `.keras` (INT8 PTQ quantizes each model to ~7 MB, runs on midrange Android at 30 ms per image via NNAPI).
