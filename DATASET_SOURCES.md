# DATASET SOURCES — FarmIQ

## 1. PlantVillage Dataset (Potato, Tomato, Bell Pepper)

### Metadata
| Field | Value |
|-------|-------|
| **Dataset Name** | PlantVillage Dataset |
| **Original Source** | PlantVillage Project (Penn State University / EPFL) |
| **Official Release** | crowdAI PlantVillage Disease Classification Challenge |
| **Primary URL (HuggingFace - Author Hosted)** | https://huggingface.co/datasets/mohanty/PlantVillage |
| **Alternative HF Mirror** | https://huggingface.co/datasets/GVJahnavi/PlantVillage_dataset |
| **Original Paper** | Mohanty, S.P., Hughes, D.P. & Salathé, M. (2016). "Using Deep Learning for Image-Based Plant Disease Detection." *Frontiers in Plant Science*. DOI: 10.3389/fpls.2016.01419 |
| **Paper URL** | http://arxiv.org/abs/1511.08060 |
| **License** | CC BY-SA 3.0 (Creative Commons Attribution-ShareAlike 3.0) |
| **Total Images** | 54,306 |
| **Image Format** | JPG (color, also available grayscale/segmented) |
| **Crops Covered** | 14 total (we extract 3: Potato, Tomato, Bell Pepper) |

### Extracted Classes for FarmIQ

#### Potato (3 classes)
| Class | Approx Count (per HF dataset) |
|-------|-------------------------------|
| Potato — Early Blight | 1,000 |
| Potato — Late Blight | 1,000 |
| Potato — Healthy | 1000 |
| **Total** | **3,000** |

#### Tomato (10 classes)
| Class | Approx Count (per HF dataset) |
|-------|-------------------------------|
| Tomato — Bacterial Spot | 2,127 |
| Tomato — Early Blight | 1,000 |
| Tomato — Late Blight | 1,909 |
| Tomato — Leaf Mold | 1,000 |
| Tomato — Septoria Leaf Spot | 1,771 |
| Tomato — Two Spotted Spider Mite | 1,676 |
| Tomato — Target Spot | 1,404 |
| Tomato — Mosaic Virus | 1,000 |
| Tomato — Yellow Leaf Curl Virus | 5,357 |
| Tomato — Healthy | 1,591 |
| **Total** | **18,835** |

#### Bell Pepper (2 classes)
| Class | Approx Count (per HF dataset) |
|-------|-------------------------------|
| Pepper, bell — Bacterial Spot | 1,000 |
| Pepper, bell — Healthy | 1,478 |
| **Total** | **2,478** |

### Notes
- Images were collected under **controlled laboratory conditions** (uniform background, consistent lighting).
- The HuggingFace-hosted version (mohanty/PlantVillage) includes a pre-defined 80/20 train/test split that prevents same-leaf leakage.
- When using this dataset, you **must cite** Mohanty et al. (2016).

---

## 2. Rice Leaf Disease Dataset (Rice)

### Metadata
| Field | Value |
|-------|-------|
| **Dataset Name** | Rice Leaf Disease Image Samples (also distributed as Rice Leaf Disease Images) |
| **Creator(s)** | Prabira Kumar Sethy, Nirmal Sankalana (original Kaggle release); widely used and re-hosted |
| **Kaggle URL** | https://www.kaggle.com/datasets/nirmalsankalana/rice-leaf-disease-image |
| **HuggingFace Mirror** | https://huggingface.co/datasets/LeafNet75/Rice-Disease-Classification-Dataset (4 classes) |
| **Alternative HF** | Multiple mirrors exist; search "rice leaf disease" on HuggingFace Hub |
| **Academic Reference** | Sethy, P.K. et al. (2020). "Image Processing Approaches for Rice Disease Identification." Also used in: Islam, G.U. & Astuti, E.Z. (2025) INOVTEK Polbeng paper. |
| **License** | CC BY 4.0 (most distributions); verify Kaggle license for the specific download. |
| **Image Format** | JPG |
| **Total Images** | ~5,896 |

### Classes for FarmIQ (4 classes)
| Class | Approx Count |
|-------|--------------|
| Bacterial Blight (白叶枯病) | 1,548 |
| Blast (稻瘟病) | 1,440 |
| Brown Spot (褐斑病) | 1,600 |
| Tungro (水稻東格魯桿狀病毒) | 1,308 |
| **Total** | **5,896** |

### Alternative Larger Rice Dataset (Optional Upgrade)
For a larger, more diverse rice dataset, consider:
- **RiceLeafDisease-BD5** (Mendeley Data): 2,545 field-collected images, 5 classes (Blast, Narrow Brown Spot, Sheath Blight, Tungro, Normal Leaf), CC BY 4.0, DOI: 10.17632/sjkptpgv79.2.
- **Paddy Doctor**: 13,876 images across 10 classes (9 diseases + normal), CC BY-SA 4.0, arXiv: 2205.11108.
- For FarmIQ v1 we use the 4-class standard dataset because it is the most widely benchmarked and every class has a meaningful sample size.

---

## 3. Summary Table

| Crop | Dataset | Classes | Total Images Used | Format | License |
|------|---------|---------|-------------------|--------|---------|
| Potato | PlantVillage | 3 (Early Blight, Late Blight, Healthy) | 3,000 | JPG | CC BY-SA 3.0 |
| Tomato | PlantVillage | 10 (Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria, Spider Mites, Target Spot, Mosaic Virus, YLCV, Healthy) | 18,835 | JPG | CC BY-SA 3.0 |
| Pepper (Bell) | PlantVillage | 2 (Bacterial Spot, Healthy) | 2,478 | JPG | CC BY-SA 3.0 |
| Rice | Rice Leaf Disease Image Samples | 4 (Bacterial Blight, Blast, Brown Spot, Tungro) | 5,896 | JPG | CC BY 4.0 |

---

## 4. Automated Download — How It Works

The `ml/preprocessing/download_datasets.py` script uses:
1. **HuggingFace `datasets` library** → downloads PlantVillage (mohanty/PlantVillage) and extracts the Potato/Tomato/Pepper subfolders.
2. **HuggingFace `datasets` library** → downloads the rice dataset from the appropriate mirror.
3. If HuggingFace access is unavailable, the script prints clear manual download instructions with direct URLs.

Run from the repository root:
```bash
pip install -r ml/requirements-training.txt
python -m ml.preprocessing.download_datasets
```
