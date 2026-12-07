# vidhai — Complete Technical & Code Documentation

> **vidhai** (meaning *"seed"* in Tamil) is an end-to-end **Plant Leaf Disease Detection, Explainable Grad-CAM Heatmap Visualization, and Lesion Annotation Web Application** built with PyTorch, MobileNetV3-Large, OpenCV, FastAPI, and vanilla HTML/CSS/JavaScript.

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [System Architecture & End-to-End Flow](#2-system-architecture--end-to-end-flow)
3. [Dataset Details: Classes, Crops, Counts & Splits](#3-dataset-details-classes-crops-counts--splits)
4. [Deep Learning Model & Training Pipeline](#4-deep-learning-model--training-pipeline)
5. [How the Heatmap Is Generated (Grad-CAM Explained)](#5-how-the-heatmap-is-generated-grad-cam-explained)
6. [How Leaf Regions Are Annotated (Bounding Boxes & Overlays)](#6-how-leaf-regions-are-annotated-bounding-boxes--overlays)
7. [Complete File-by-File Code Walkthrough](#7-complete-file-by-file-code-walkthrough)
   - [7.1 `requirements.txt`](#71-requirementstxt)
   - [7.2 `scripts/download_dataset.py`](#72-scriptsdownload_datasetpy)
   - [7.3 `scripts/train_model.py`](#73-scriptstrain_modelpy)
   - [7.4 `scripts/evaluate_model.py`](#74-scriptsevaluate_modelpy)
   - [7.5 `src/__init__.py`](#75-src__init__py)
   - [7.6 `src/model.py`](#76-srcmodelpy)
   - [7.7 `src/disease_info.py`](#77-srcdisease_infopy)
   - [7.8 `src/annotator.py`](#78-srcannotatorpy)
   - [7.9 `src/app.py`](#79-srcapppy)
   - [7.10 `static/index.html`](#710-staticindexhtml)
   - [7.11 `static/styles.css`](#711-staticstylescss)
   - [7.12 `static/app.js`](#712-staticappjs)
   - [7.13 `static/samples/` & `models/`](#713-staticsamples--models)
8. [API Reference (`src/app.py`)](#8-api-reference-srcapppy)
9. [Observed Model Performance & Per-Class Test Metrics](#9-observed-model-performance--per-class-test-metrics)
10. [How to Run Locally](#10-how-to-run-locally)

---

## 1. What Is This Project?

**vidhai** takes a photo of a plant leaf uploaded by a user (or chosen from built-in sample leaves) and performs four tasks in real time:

1. **Classifies the leaf condition** across **38 PlantVillage classes** (covering **14 crop species** — 26 diseased classes and 12 healthy classes) using a fine-tuned **MobileNetV3-Large** neural network.
2. **Explains the prediction visually with Grad-CAM** (Gradient-weighted Class Activation Mapping), generating a full-color **Heatmap** showing which pixels on the leaf drove the model's decision.
3. **Automatically annotates lesion regions** by thresholding the Grad-CAM map and extracting OpenCV morphological contours to draw tight **bounding boxes**, **corner brackets**, **pill labels**, and a translucent warm highlight around up to the top 5 affected areas (or a clean green inspection border if the leaf is healthy).
4. **Provides actionable agronomy guidance** from a built-in structured pathology dictionary (`src/disease_info.py`) including pathogen name, pathogen type (Fungus, Bacterium, Oomycete, Virus, Mite, or Healthy), severity level, observed symptoms, preventive measures, and recommended treatment.

### Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning & Training | PyTorch (`torch >= 2.5.0`), Torchvision (`torchvision >= 0.20.0`), `MobileNetV3-Large` (`IMAGENET1K_V2`) |
| Explainability & Computer Vision | PyTorch Forward/Backward Hooks (Grad-CAM), OpenCV (`opencv-python >= 4.10.0`), Pillow (`pillow >= 10.4.0`), NumPy (`numpy >= 2.0.0`) |
| Evaluation & Data Splitting | `scikit-learn >= 1.5.0` (`StratifiedShuffleSplit`, `accuracy_score`, `f1_score`, `classification_report`) |
| Backend Web Server | FastAPI (`fastapi >= 0.115.0`), Uvicorn (`uvicorn >= 0.32.0`), `python-multipart` |
| Frontend UI | Vanilla HTML5, CSS3, ES6+ JavaScript (`fetch`, `FormData`, `FileReader`, Drag-and-Drop API) |
| Dataset Downloader | `requests >= 2.32.0`, `tqdm >= 4.66.0`, Python `zipfile` |

---

## 2. System Architecture & End-to-End Flow

```text
User Browser (static/index.html + static/app.js + static/styles.css)
   │
   │  1. Drag-and-drop / file picker / sample leaf click
   │  2. POST /api/analyze (multipart/form-data image file, max 15 MB)
   ▼
FastAPI Backend (src/app.py)
   │  - Loads trained checkpoint (models/vidhai_mobilenetv3.pth) at startup via lifespan()
   │  - Validates MIME type & size -> calls analyze_leaf_image()
   ▼
Inference & Explainability Engine (src/annotator.py + src/model.py)
   │  1. Resize display copy (max dimension 768 px) & convert RGB -> BGR
   │  2. Preprocess PIL image to 224x224 normalized tensor
   │  3. Forward pass -> Softmax probabilities -> Top-3 predictions
   │  4. Grad-CAM forward + backward hooks on model.features[-1] -> [0, 1] heatmap
   │  5. If diseased: progressive thresholding + OpenCV contours -> up to 5 bounding boxes
   │  6. Render "Annotated" image + "Heatmap" (COLORMAP_TURBO) + "Original" -> base64 JPEG URLs
   ▼
Knowledge Lookup (src/disease_info.py)
   │  - Looks up 38-class DISEASE_INFO dictionary for symptoms, pathogen, severity, prevention, treatment
   ▼
JSON Response -> Frontend renders tabs (Annotated / Heatmap / Original), metrics, & guidance
```

---

## 3. Dataset Details: Classes, Crops, Counts & Splits

### Source & Structure

- **Dataset Name**: **PlantVillage** (RGB Color split)
- **Mirror Used**: Hugging Face [`mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage) (`raw/color/` images + `splits/color_train.txt` + `splits/color_test.txt`)
- **Total Images on Disk (`data/raw/color/`)**: **54,305** RGB leaf images
- **Official Split Files**:
  - `data/splits/color_train.txt`: **43,596** image paths
  - `data/splits/color_test.txt`: **10,709** image paths
  - Total across splits: `43,596 + 10,709 = 54,305` images (exact 100% match, ~80.3% train / ~19.7% test).

### How Many Classes & Crops?

- **Total Classes**: **38 classes**
- **Diseased Classes**: **26**
- **Healthy Classes**: **12**
- **Total Crop Species Covered**: **14 crops**
  1. Apple (4 classes: 3 diseased, 1 healthy)
  2. Blueberry (1 class: healthy only)
  3. Cherry (including sour) (2 classes: 1 diseased, 1 healthy)
  4. Corn (Maize) (4 classes: 3 diseased, 1 healthy)
  5. Grape (4 classes: 3 diseased, 1 healthy)
  6. Orange (1 class: Huanglongbing / Citrus greening)
  7. Peach (2 classes: 1 diseased, 1 healthy)
  8. Bell Pepper (2 classes: 1 diseased, 1 healthy)
  9. Potato (3 classes: 2 diseased, 1 healthy)
  10. Raspberry (1 class: healthy only)
  11. Soybean (1 class: healthy only)
  12. Squash (1 class: Powdery mildew)
  13. Strawberry (2 classes: 1 diseased, 1 healthy)
  14. Tomato (10 classes: 9 diseased, 1 healthy)

### All 38 Dataset Classes & Exact Image Counts

| # | Class Folder Key | Crop | Condition | Raw Images (`data/raw/color`) | Official Test Support (`color_test.txt`) |
|---:|---|---|---|---:|---:|
| 1 | `Apple___Apple_scab` | Apple | Apple Scab (Fungus) | 630 | 127 |
| 2 | `Apple___Black_rot` | Apple | Black Rot / Frogeye Leaf Spot (Fungus) | 621 | 146 |
| 3 | `Apple___Cedar_apple_rust` | Apple | Cedar Apple Rust (Fungus) | 275 | 52 |
| 4 | `Apple___healthy` | Apple | Healthy Leaf | 1,645 | 286 |
| 5 | `Blueberry___healthy` | Blueberry | Healthy Leaf | 1,502 | 324 |
| 6 | `Cherry_(including_sour)___Powdery_mildew` | Cherry | Powdery Mildew (Fungus) | 1,052 | 219 |
| 7 | `Cherry_(including_sour)___healthy` | Cherry | Healthy Leaf | 854 | 123 |
| 8 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | Corn (Maize) | Gray Leaf Spot (Fungus) | 513 | 107 |
| 9 | `Corn_(maize)___Common_rust_` | Corn (Maize) | Common Rust (Fungus) | 1,192 | 217 |
| 10 | `Corn_(maize)___Northern_Leaf_Blight` | Corn (Maize) | Northern Corn Leaf Blight (Fungus) | 985 | 220 |
| 11 | `Corn_(maize)___healthy` | Corn (Maize) | Healthy Leaf | 1,162 | 250 |
| 12 | `Grape___Black_rot` | Grape | Black Rot (Fungus) | 1,180 | 168 |
| 13 | `Grape___Esca_(Black_Measles)` | Grape | Esca / Black Measles (Fungus) | 1,383 | 284 |
| 14 | `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | Isariopsis Leaf Blight (Fungus) | 1,076 | 204 |
| 15 | `Grape___healthy` | Grape | Healthy Leaf | 423 | 100 |
| 16 | `Orange___Haunglongbing_(Citrus_greening)` | Orange (Citrus) | Huanglongbing / Citrus Greening (Bacterium) | 5,507 | 980 |
| 17 | `Peach___Bacterial_spot` | Peach | Bacterial Spot (Bacterium) | 2,297 | 542 |
| 18 | `Peach___healthy` | Peach | Healthy Leaf | 360 | 71 |
| 19 | `Pepper,_bell___Bacterial_spot` | Bell Pepper | Bacterial Spot (Bacterium) | 997 | 166 |
| 20 | `Pepper,_bell___healthy` | Bell Pepper | Healthy Leaf | 1,478 | 283 |
| 21 | `Potato___Early_blight` | Potato | Early Blight (Fungus) | 1,000 | 164 |
| 22 | `Potato___Late_blight` | Potato | Late Blight (Oomycete) | 1,000 | 212 |
| 23 | `Potato___healthy` | Potato | Healthy Leaf | 152 | 32 |
| 24 | `Raspberry___healthy` | Raspberry | Healthy Leaf | 371 | 162 |
| 25 | `Soybean___healthy` | Soybean | Healthy Leaf | 5,090 | 973 |
| 26 | `Squash___Powdery_mildew` | Squash | Powdery Mildew (Fungus) | 1,835 | 378 |
| 27 | `Strawberry___Leaf_scorch` | Strawberry | Leaf Scorch (Fungus) | 1,109 | 200 |
| 28 | `Strawberry___healthy` | Strawberry | Healthy Leaf | 456 | 80 |
| 29 | `Tomato___Bacterial_spot` | Tomato | Bacterial Spot (Bacterium) | 2,127 | 436 |
| 30 | `Tomato___Early_blight` | Tomato | Early Blight (Fungus) | 1,000 | 215 |
| 31 | `Tomato___Late_blight` | Tomato | Late Blight (Oomycete) | 1,909 | 375 |
| 32 | `Tomato___Leaf_Mold` | Tomato | Leaf Mold (Fungus) | 952 | 172 |
| 33 | `Tomato___Septoria_leaf_spot` | Tomato | Septoria Leaf Spot (Fungus) | 1,771 | 337 |
| 34 | `Tomato___Spider_mites Two-spotted_spider_mite` | Tomato | Two-Spotted Spider Mite Damage (Mite) | 1,676 | 320 |
| 35 | `Tomato___Target_Spot` | Tomato | Target Spot (Fungus) | 1,404 | 288 |
| 36 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato | Tomato Yellow Leaf Curl Virus (Virus) | 5,357 | 1,100 |
| 37 | `Tomato___Tomato_mosaic_virus` | Tomato | Tomato Mosaic Virus (Virus) | 373 | 66 |
| 38 | `Tomato___healthy` | Tomato | Healthy Leaf | 1,591 | 330 |
| **Total** | **38 Classes** | **14 Crops** | **26 Diseased + 12 Healthy** | **54,305** | **10,709** |

---

## 4. Deep Learning Model & Training Pipeline

### Model Architecture (`MobileNetV3-Large`)

- Defined in `src/model.py` (`build_mobilenet_v3`).
- Backbone: `torchvision.models.mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)`.
- Classifier Head Replacement: `model.classifier[3]` (`nn.Linear(in_features=1280, out_features=38)`).
- Why MobileNetV3-Large?
  1. Uses depthwise-separable convolutions, inverted residuals, Squeeze-and-Excitation (SE) channel attention, and Hard-Swish activations (~5.4M parameters).
  2. Fast enough on standard CPU hardware for real-time web inference + Grad-CAM backpropagation in tens of milliseconds.
  3. Its final convolutional stage `model.features[-1]` outputs a **`960 × 7 × 7`** spatial tensor before `avgpool`, giving rich spatial resolution for Grad-CAM heatmaps and lesion localization.

### How Training Works (`scripts/train_model.py` & Saved Run in `models/training_metrics.json`)

1. **Class-Balanced Sampling (`cap_samples_per_class`)**:
   - Raw `color_train.txt` is heavily imbalanced (e.g., `Potato___healthy` has 120 train images while `Orange___Haunglongbing_(Citrus_greening)` has over 4,500).
   - Each class was capped at **`max_per_class = 200`** in the saved checkpoint run (`models/training_metrics.json`), yielding **7,520** balanced images while keeping 100% of minority classes. *(Note: the current CLI default in `scripts/train_model.py` is `--max-per-class 250`, `--epochs 12`, `--stem-idx 14`.)*
2. **Stratified Train / Validation Split**:
   - `StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)` splits the balanced pool into **6,392 training images** (85%) and **1,128 validation images** (15%).
   - The official `color_test.txt` (**10,709 images**) is never seen during training or validation.
3. **2-View Feature Caching (`extract_spatial_features`)**:
   - Rather than recomputing the lower convolutional stem on CPU every epoch, the pretrained stem `model.features[:stem_idx]` is frozen and run once over:
     - **1 clean view** (`get_eval_transform`: Resize `224×224`, ImageNet normalization) -> `6,392` tensors.
     - **1 augmented view** (`get_train_transform`: `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.25)`, `RandomRotation(20)`, `ColorJitter(0.2, 0.2, 0.2, 0.04)`) -> `6,392` tensors.
   - Concatenated into **`12,784` spatial feature maps** for training, plus `1,128` clean feature maps for validation.
4. **Upper-Block Fine-Tuning**:
   - During each training epoch, `augment_spatial_batch` applies random horizontal (`p=0.5`, `dim=3`) and vertical (`p=0.25`, `dim=2`) flips directly to the cached `7×7` spatial tensors.
   - `head_features` (`model.features[stem_idx:]`, which includes `model.features[-1]`) and `model.classifier` are trained with:
     - **Loss**: `CrossEntropyLoss(label_smoothing=0.05)`
     - **Optimizer**: `AdamW` (`lr=5e-4` for `head_features`, `lr=1e-3` for `classifier`, `weight_decay=1e-4`)
     - **Scheduler**: `CosineAnnealingLR(T_max=epochs)`
   - Whenever `val_acc` improves, `head_features` weights are copied back into `model.features[stem_idx:]` and the full `model.state_dict()` is saved to `models/vidhai_mobilenetv3.pth`.
5. **Final Official Test Evaluation**:
   - Best checkpoint is reloaded and evaluated end-to-end on all **10,709** images in `color_test.txt`.

---

## 5. How the Heatmap Is Generated (Grad-CAM Explained)

The heatmap is generated in `_compute_gradcam()` inside `src/annotator.py` and turned into a visual overlay inside `_render_annotations()`.

### Step-by-Step Grad-CAM Algorithm

1. **Prepare the Input Tensor**:
   - The uploaded image is converted to RGB (`Image.open(...).convert("RGB")`), preprocessed with `get_eval_transform(224)` (resized to `224 × 224` and normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`), and wrapped in a batch of size 1 (`[1, 3, 224, 224]`) with `requires_grad_(True)`.
2. **Register Forward and Backward Hooks on `model.features[-1]`**:
   - `get_target_conv_layer(model)` returns `model.features[-1]` (the final convolutional block of MobileNetV3-Large, outputting `[1, 960, 7, 7]`).
   - `fwd_hook` captures the forward activation map $A \in \mathbb{R}^{C \times H \times W}$ (`960 × 7 × 7`).
   - `bwd_hook` (`register_full_backward_hook`) captures the gradient $\frac{\partial y^c}{\partial A}$ flowing back into that layer.
3. **Backpropagate the Top Predicted Class Score**:
   - A forward pass produces `logits` of shape `[1, 38]`.
   - `score = logits[0, target_idx]` selects the raw logit of the winning predicted class $c$.
   - `score.backward()` computes gradients of that specific class score with respect to the feature maps at `model.features[-1]`.
   - Both hooks are always removed inside a `finally:` block to avoid memory leaks.
4. **Channel Importance Weights (Global Average Pooling of Gradients)**:
   - `weights = grad.mean(dim=(1, 2), keepdim=True)` computes the average gradient across the `7 × 7` spatial grid for each of the 960 channels:
     $$\alpha_k^c = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A_{k,i,j}}$$
5. **Weighted Combination + ReLU**:
   - `cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()`
   - Multiplies each feature map $A_k$ by its channel importance $\alpha_k^c$, sums across all 960 channels, and applies $\text{ReLU}(\cdot)$ so only features that **positively increase** the predicted disease class score are kept:
     $$L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A_k\right)$$
6. **Min-Max Normalization to `[0, 1]`**:
   - If `cam.max() > 1e-8`:
     $$\text{cam}_{\text{norm}} = \frac{\text{cam} - \min(\text{cam})}{\max(\text{cam}) - \min(\text{cam}) + 10^{-8}}$$
   - Otherwise returns an all-zero array.
7. **Bicubic Upsampling to Display Resolution**:
   - `cv2.resize(cam, (out_w, out_h), interpolation=cv2.INTER_CUBIC)` upsamples the `7 × 7` map smoothly to match the display image dimensions (`max_dim <= 768` px), then clips values to `[0.0, 1.0]`.
8. **Color Mapping & Alpha Blending (`_render_annotations`)**:
   - Converts normalized `[0, 1]` float array to `uint8` `[0, 255]`.
   - Applies OpenCV's perceptually uniform **`cv2.COLORMAP_TURBO`** (cool blue = low relevance, green/yellow = moderate relevance, bright red = highest disease relevance).
   - Blends the heatmap onto the original BGR image using `cv2.addWeighted(bgr_img, 0.58, heatmap_color, 0.42, 0)` (58% original leaf + 42% Turbo heatmap).

---

## 6. How Leaf Regions Are Annotated (Bounding Boxes & Overlays)

Lesion annotation happens in `_extract_lesion_boxes()` and `_render_annotations()` in `src/annotator.py`.

### Healthy vs. Diseased Branching

- **If `is_healthy == True`** (any of the 12 healthy classes):
  - No lesion bounding boxes are extracted (`boxes = []`, `affected_area_pct = 0.0`).
  - `_render_annotations` draws a 4-pixel emerald green border (`BGR (64, 175, 48)`) around the frame (`6, 6` to `w-7, h-7`) and a green pill label: `Healthy Leaf (XX.X%)`.
- **If `is_healthy == False`** (any of the 26 diseased classes):
  - Runs `_extract_lesion_boxes(cam, bgr_display, max_boxes=5)` to isolate focused lesion clusters.

### Step-by-Step Lesion Box Extraction (`_extract_lesion_boxes`)

1. **Noise Floor Filtering**:
   - `min_area = max(140.0, img_area * 0.004)` ignores tiny spurious blobs smaller than `140 px²` or `0.4%` of the display image area.
2. **Progressive Thresholding (`0.58 -> 0.45 -> 0.35`)**:
   - Tries high confidence threshold `0.58` first so boxes stay tight around the worst lesions; if no valid contours pass `min_area`, steps down to `0.45`, then `0.35`.
3. **Morphological Cleanup**:
   - Builds a `7 × 7` elliptical kernel (`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))`).
   - Runs `MORPH_OPEN` (removes isolated speck noise) followed by `MORPH_CLOSE` (fills small holes inside lesion masks).
4. **Contour Extraction & Oversized-Blob Tightening**:
   - Calls `cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` and `cv2.boundingRect(cnt)`.
   - **Smart Tightening**: If a single Grad-CAM blob covers more than **65%** of the entire image (`area > 0.65 * img_area`), it slices that region (`sub_cam`) and re-thresholds it at `max(thresh + 0.18, 72nd percentile of sub_cam)` so the box tightens onto the peak lesion cores instead of boxing the whole leaf.
5. **Peak-Activation Fallback**:
   - If even `0.35` produces zero boxes, it finds the single brightest pixel `(py, px) = argmax(cam)` and centers a fallback box of size `max(48, 24% of width) × max(48, 24% of height)` around that peak.
6. **Ranking & Normalization**:
   - Each box computes its mean Grad-CAM score (`score = mean(cam[y:y+bh, x:x+bw])`).
   - Boxes are sorted descending by `score`, truncated to **`max_boxes = 5`**, assigned `id = 1..5`, and enriched with normalized coordinates (`x_norm`, `y_norm`, `w_norm`, `h_norm`) for API consumers.
7. **Affected Area Percentage**:
   - `affected_area_pct = round(float((cam >= 0.45).mean() * 100.0), 1)` estimates what percentage of the image has Grad-CAM activation $\ge 0.45$.

### Visual Rendering of Annotated Image (`_render_annotations`)

1. **Warm Translucent Lesion Tint**:
   - Computes `focus_mask = clip((cam - 0.35) / 0.65, 0.0, 1.0)` and blends a crimson/orange BGR tint `(40, 65, 235)` at up to `28%` opacity over activated regions (`alpha = focus_mask * 0.28`).
2. **Bounding Boxes & Bold Corner Brackets**:
   - Box `#1` (highest activation score) is drawn in **crimson** (`BGR (45, 58, 228)`).
   - Boxes `#2`–`#5` are drawn in **amber** (`BGR (24, 146, 245)`).
   - Each box has a `2px` outline plus `4px`-thick L-shaped corner brackets (`corner_len = max(10, min(22, bw // 4, bh // 4))`) on all four corners.
3. **High-Contrast Pill Labels (`_draw_label_pill`)**:
   - Box `#1` gets `#1 <Disease Name>`; boxes `#2+` get `Lesion #2`, etc.
   - Automatically clamps label coordinates within image bounds (flipping below the top edge if there isn't room above the box).
   - Bottom-left summary pill displays `Detected: <Disease Name> (XX.X%)` on a dark slate background `BGR (28, 36, 46)`.

---

## 7. Complete File-by-File Code Walkthrough

### 7.1 `requirements.txt`

Lists the 11 Python package dependencies with minimum version pins:
- `torch>=2.5.0`, `torchvision>=0.20.0` — neural network definition, ImageNetV2 weights, transforms, training & Grad-CAM.
- `fastapi>=0.115.0`, `uvicorn>=0.32.0`, `python-multipart>=0.0.12` — HTTP API server, ASGI runner, and `UploadFile` multipart form parsing.
- `opencv-python>=4.10.0`, `pillow>=10.4.0`, `numpy>=2.0.0` — image decoding, resizing, contours, colormaps, JPEG encoding.
- `scikit-learn>=1.5.0` — stratified train/val split and classification metrics (`accuracy_score`, `f1_score`, `classification_report`).
- `requests>=2.32.0`, `tqdm>=4.66.0` — streaming dataset download with progress bars.

---

### 7.2 `scripts/download_dataset.py`

Automates downloading and extracting the PlantVillage dataset from Hugging Face (`https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main`).

- **Constants**:
  - `HF_BASE`: Hugging Face main branch URL.
  - `PROJECT_ROOT`, `DATA_DIR` (`data/`), `SPLITS_DIR` (`data/splits/`), `ZIP_PATH` (`data/data.zip`).
- **`download_file(url, dest, chunk_size=1MB)`**:
  - Creates parent folders if missing.
  - Sends an HTTP `HEAD` request to check `content-length`; if `dest` already exists with matching byte size, skips re-downloading.
  - Otherwise streams `GET` in 1 MB chunks with a `tqdm` byte progress bar.
- **`extract_color_images(zip_path, target_dir)`**:
  - Opens `data.zip` and filters `zf.infolist()` strictly to files starting with `"raw/color/"` (ignoring grayscale/segmented copies in the archive to save disk space).
  - Skips any image already extracted with matching `file_size`; writes missing images into `data/raw/color/...`.
- **`main()`**:
  - Downloads `color_train.txt` and `color_test.txt` into `data/splits/`.
  - Checks if `data/raw/color/` already contains `>= 54000` files; if so, exits early (`[skip]`).
  - Otherwise downloads `data.zip`, extracts `raw/color/`, and deletes the ~2 GB `data.zip` once `count >= 54000` to keep the workspace clean.

---

### 7.3 `scripts/train_model.py`

Trains MobileNetV3-Large on PlantVillage and saves the best checkpoint + metrics JSON.

- **`PlantVillageSplitDataset(Dataset)`**:
  - PyTorch `Dataset` taking `[(Path, int_label), ...]` and an optional `transform`.
  - `__getitem__` opens each image with Pillow, converts to `"RGB"`, applies `transform`, and returns `(tensor, label)`.
- **`load_split_entries(data_dir, split_file)`**:
  - Reads non-empty lines from `color_train.txt` or `color_test.txt` (lines look like `raw/color/Apple___Apple_scab/<uuid>.JPG`).
  - Derives `class_name = rel_path.parent.name`, verifies `full_path.exists()`, and returns `(entries, sorted(classes_set))`.
- **`cap_samples_per_class(samples, max_per_class, seed)`**:
  - Groups samples by integer class index and randomly downsamples any class exceeding `max_per_class` using `random.Random(seed).sample(...)` (if `max_per_class <= 0`, keeps all).
- **`extract_spatial_features(stem, samples, transform, batch_size, device, label)`**:
  - Runs the frozen lower network `stem` once in `torch.no_grad()` over a `DataLoader` and concatenates all `(N, C, H, W)` feature tensors and labels on CPU. This speeds up multi-epoch CPU training dramatically.
- **`augment_spatial_batch(x)`**:
  - Applies random spatial horizontal flip (`dims=[3]`, `p=0.5`) and vertical flip (`dims=[2]`, `p=0.25`) directly on the cached `7 × 7` spatial feature batch during each epoch.
- **`evaluate_predictions(model, loader, class_names, device)`**:
  - Runs full end-to-end inference on the test `DataLoader` and computes `accuracy`, `macro_f1`, `weighted_f1`, and `classification_report(..., output_dict=True)`.
- **`main()`**:
  - Parses CLI args: `--data-dir`, `--output-dir`, `--max-per-class` (default `250`), `--epochs` (default `12`), `--stem-idx` (default `14`), `--batch-size` (default `64`), `--img-size` (default `224`), `--seed` (default `42`).
  - Limits CPU threads (`min(6, os.cpu_count() or 4)`) when running on CPU.
  - Builds balanced pool -> 85/15 `StratifiedShuffleSplit` -> extracts 1 clean + 1 augmented train view + 1 clean val view -> trains `model.features[stem_idx:]` + `model.classifier` with `AdamW` + `CosineAnnealingLR` + `CrossEntropyLoss(label_smoothing=0.05)` -> saves best checkpoint to `models/vidhai_mobilenetv3.pth` -> evaluates on `color_test.txt` -> writes `models/training_metrics.json`.

---

### 7.4 `scripts/evaluate_model.py`

Standalone test-split evaluator with **checkpoint-and-resume support** (useful on slower CPUs).

- Parses `--data-dir`, `--checkpoint` (`models/vidhai_mobilenetv3.pth`), `--metrics-out` (`models/training_metrics.json`), and `--batch-size` (default `128`).
- Loads the saved checkpoint with `load_checkpoint()`, reads `color_test.txt`, and checks for `models/.eval_cache.json`.
- If `.eval_cache.json` exists and matches `len(test_samples)`, resumes from `start_idx = len(all_preds)` instead of restarting from scratch.
- Every 5 batches (or at the final batch), writes intermediate `preds` and `targets` to `.eval_cache.json`.
- Computes `accuracy`, `macro_f1`, `weighted_f1`, and `classification_report`, writes `models/training_metrics.json`, deletes `.eval_cache.json` on completion, and prints a JSON summary to stdout.

---

### 7.5 `src/__init__.py`

Package marker file with docstring `"""vidhai — Plant Disease Detection System package."""` so `src` is importable as a Python package (`uvicorn src.app:app`).

---

### 7.6 `src/model.py`

Shared model definition, transforms, Grad-CAM layer selector, and checkpoint loader used by both training scripts and the FastAPI server.

- **Constants**:
  - `IMAGENET_MEAN = [0.485, 0.456, 0.406]`
  - `IMAGENET_STD = [0.229, 0.224, 0.225]`
  - `DEFAULT_IMG_SIZE = 224`
- **`build_mobilenet_v3(num_classes, pretrained=True)`**:
  - Instantiates `models.mobilenet_v3_large` with `MobileNet_V3_Large_Weights.IMAGENET1K_V2` (or `None`), reads `model.classifier[3].in_features` (`1280`), and replaces `model.classifier[3]` with `nn.Linear(in_features, num_classes)`.
- **`get_train_transform(img_size=224)`**:
  - `RandomResizedCrop(224, scale=(0.75, 1.0))` -> `RandomHorizontalFlip(0.5)` -> `RandomVerticalFlip(0.25)` -> `RandomRotation(20)` -> `ColorJitter(0.2, 0.2, 0.2, 0.04)` -> `ToTensor()` -> `Normalize(IMAGENET_MEAN, IMAGENET_STD)`.
- **`get_eval_transform(img_size=224)`**:
  - Deterministic `Resize((224, 224))` -> `ToTensor()` -> `Normalize(IMAGENET_MEAN, IMAGENET_STD)`.
- **`get_target_conv_layer(model)`**:
  - Returns `model.features[-1]` — the final convolutional block targeted by Grad-CAM.
- **`load_checkpoint(checkpoint_path, device="cpu")`**:
  - Calls `torch.load(checkpoint_path, map_location=device, weights_only=False)`, extracts `class_names` and `img_size`, builds MobileNetV3-Large (`pretrained=False`), loads `model_state_dict`, moves to `device`, sets `model.eval()`, and returns `(model, class_names, img_size)`.

---

### 7.7 `src/disease_info.py`

Structured pathology knowledge base covering all 38 PlantVillage classes.

- **`DiseaseRecord(TypedDict)`**: Defines schema with 10 fields: `crop`, `disease_name`, `is_healthy`, `pathogen_type`, `pathogen`, `severity`, `summary`, `symptoms`, `preventive_measures`, `treatment`.
- **`_healthy_record(crop)`**: Helper generating standardized healthy-leaf metadata, general preventive care (morning drip irrigation, spacing, weekly underside inspection, tool sanitation), and `"No chemical or biological treatment needed"`.
- **`DISEASE_INFO: dict[str, DiseaseRecord]`**: Maps every exact PlantVillage class key (all 38 keys) to detailed crop-specific pathology data (e.g., *Venturia inaequalis* for Apple Scab, *Phytophthora infestans* for Potato/Tomato Late Blight, *Candidatus Liberibacter asiaticus* for Citrus Greening, *Tetranychus urticae* for Two-Spotted Spider Mite, *Begomovirus* for TYLCV, *Tobamovirus* for ToMV).
- **`get_disease_info(class_name)`**: Returns `DISEASE_INFO[class_name]`, with a graceful fallback parser (`class_name.split("___", 1)`) in case an unseen class name is ever passed.

---

### 7.8 `src/annotator.py`

Core runtime pipeline combining classification, Grad-CAM heatmap generation, lesion contour extraction, image rendering, and JSON payload construction.

- **`_encode_jpeg_data_url(bgr_img, quality=92)`**: Encodes an OpenCV BGR array with `cv2.imencode(".jpg", ...)` and returns a `data:image/jpeg;base64,...` string ready to drop directly into `<img src="...">` and `<a download href="...">`.
- **`_resize_for_display(rgb_img, max_dim=768)`**: Downscales images larger than `768 px` using `cv2.INTER_AREA` while preserving aspect ratio (smaller images are copied untouched).
- **`_compute_gradcam(model, input_tensor, target_idx, out_w, out_h)`**: Computes normalized `[0, 1]` Grad-CAM map (detailed in Section 5).
- **`_extract_lesion_boxes(cam, bgr_img, max_boxes=5)`**: Extracts up to 5 ranked bounding boxes with progressive thresholding, morphology, oversized-blob splitting, and peak fallback (detailed in Section 6).
- **`_draw_label_pill(img, text, x, y, bg_color, text_color)`**: Draws readable anti-aliased OpenCV text (`FONT_HERSHEY_SIMPLEX`, `LINE_AA`) inside a solid padded rectangle clamped inside image boundaries.
- **`_render_annotations(bgr_img, cam, disease_name, confidence, is_healthy, boxes)`**: Generates both `annotated` and `heatmap_overlay` BGR images.
- **`analyze_leaf_image(image_bytes, model, class_names, img_size=224, device="cpu")`**:
  1. Opens raw bytes via `Image.open(io.BytesIO(image_bytes)).convert("RGB")`.
  2. Creates `rgb_display` / `bgr_display` (max 768 px).
  3. Preprocesses `pil_img` into `[1, 3, 224, 224]` tensor (`requires_grad_(True)`).
  4. Runs `torch.no_grad()` forward pass + `F.softmax(logits, dim=1)` -> extracts `topk(k=3)` predictions.
  5. Calls `_compute_gradcam` for `pred_idx`.
  6. Extracts `boxes` (if diseased) and renders `annotated_bgr` and `heatmap_bgr`.
  7. Computes `affected_area_pct` (`(cam >= 0.45).mean() * 100.0` if diseased else `0.0`).
  8. Returns dictionary with `prediction`, `top_predictions`, `regions`, `images` (`original`, `annotated`, `heatmap`), and `dimensions`.

---

### 7.9 `src/app.py`

FastAPI web application exposing the UI and REST endpoints.

- **Constants**:
  - `MODEL_PATH = PROJECT_ROOT / "models" / "vidhai_mobilenetv3.pth"`
  - `METRICS_PATH = PROJECT_ROOT / "models" / "training_metrics.json"`
  - `STATIC_DIR = PROJECT_ROOT / "static"`
  - `MAX_UPLOAD_BYTES = 15 * 1024 * 1024` (15 MB)
- **`STATE` dictionary**: Holds `model`, `class_names`, `img_size`, `device`, and `metrics` in memory.
- **`lifespan(_app)`**: Async context manager executed on startup; auto-selects `"cuda"` if available else `"cpu"`, loads `vidhai_mobilenetv3.pth` via `load_checkpoint()`, and loads `training_metrics.json`.
- **Static mounting**: `app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")`.
- **Routes**: `GET /`, `GET /api/health`, `GET /api/samples`, `POST /api/analyze` (detailed in Section 8).
- **`__main__` entrypoint**: Runs `uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=False)`.

---

### 7.10 `static/index.html`

Single-page botanical web interface with three structural regions:

1. **Sticky Topbar (`header.topbar`)**: Brand title (`vidhai`), tagline, and `#model-badge` status pill.
2. **Upload & Scan Card (`section.card.upload-card`)**:
   - Accessible `#dropzone` (`tabindex="0"`, `role="button"`) wrapping a hidden `<input id="file-input" type="file" accept="image/*" />`.
   - `#dropzone-empty` prompt (JPG, PNG, WebP up to 15 MB).
   - `#preview-wrapper` showing `#preview-img`, animated `#scan-beam`, `#file-name`, `Choose Another` (`#change-btn`), and `Scan Leaf` (`#scan-btn`).
   - `#samples-bar` containing dynamically populated `#samples-list` buttons, plus `#error-box` alert banner.
3. **Results Grid (`section#results-section.results-grid`)**:
   - **Left Card (`viewer-card`)**: View switcher tabs (`Annotated`, `Heatmap`, `Original`), `#result-image` display frame, `#region-summary`, and `#download-btn` (`download="vidhai_annotated_leaf.jpg"`).
   - **Right Card (`diagnosis-card`)**: `#health-badge`, `#confidence-pill`, `#disease-title`, `#crop-subtitle`, 4-cell `.meta-grid` (`#pathogen-type`, `#pathogen-name`, `#severity-level`, `#affected-area`), `#disease-summary`, `#preventive-list`, `#symptoms-list`, `#treatment-list`, and `#top-predictions` probability bars.

---

### 7.11 `static/styles.css`

Clean botanical design system using CSS custom properties in `:root`:

- Palette: soft sage background (`--bg: #f4f7f4`), white cards (`--surface: #ffffff`), forest green primary (`--primary: #1f7a45`), crimson danger (`--danger: #c6362b`).
- **Scan-beam animation**: `.scan-beam` + `@keyframes scan-sweep` sweeps a glowing emerald laser line (`#34d399` / `#a7f3d0`) vertically from `4%` to `94%` and back every `1.2s` while `/api/analyze` is in flight.
- **Responsive layout**: `.results-grid` uses a `1fr 1.15fr` two-column CSS Grid on desktop and collapses to `1fr` single-column at `@media (max-width: 880px)`.
- **Utility classes**: `.hidden { display: none !important; }`, `.health-badge.diseased` / `.healthy`, `.preventive-block` tinted green highlight box, `.pred-bar-bg` / `.pred-bar-fill` probability bars.

---

### 7.12 `static/app.js`

Client-side controller wiring UI events and API calls:

- **`initStatusAndSamples()`**: Runs on page load; calls `GET /api/health` to update `#model-badge` (e.g. `38 Classes Ready • 97.9% Test Acc`) and `GET /api/samples` to render sample leaf chips. Clicking a sample chip fetches the sample JPEG as a `Blob`, wraps it in a `File`, previews it, and immediately invokes `scanSelectedFile()`.
- **`setSelectedFile(file)`**: Stores `selectedFile`, displays filename, and uses `FileReader.readAsDataURL()` to preview the leaf image inside `.scanner-box`.
- **`scanSelectedFile()`**: Disables buttons, turns on `#scan-beam`, sends `POST /api/analyze` with `FormData`, handles error responses, and calls `renderResults(payload)` (always cleaning up the scan beam in `finally`).
- **`setImageView(view)`**: Switches `.tab-btn.active` and swaps `#result-image.src` between `currentImages.annotated`, `currentImages.heatmap`, and `currentImages.original`.
- **`renderResults(data)`**: Populates all diagnosis badges, metadata grid, bullet lists (`preventive_measures`, `symptoms`, `treatment`), top-3 confidence bars, and sets `#download-btn.href` to the annotated JPEG data URL, then smoothly scrolls `#results-section` into view.
- **Drag-and-Drop & Keyboard Accessibility**: Handles `click`, `keydown` (`Enter` / `Space`), `dragover`, `dragleave`, and `drop` on `#dropzone`.

---

### 7.13 `static/samples/` & `models/`

- **`static/samples/`** (6 built-in test leaf images):
  - `apple_scab.jpg`
  - `corn_common_rust.jpg`
  - `grape_black_rot.jpg`
  - `potato_late_blight.jpg`
  - `tomato_early_blight.jpg`
  - `tomato_healthy.jpg`
- **`models/`**:
  - `vidhai_mobilenetv3.pth` (~16.4 MB / `17,208,953` bytes): Saved PyTorch checkpoint containing `"architecture"`, `"class_names"`, `"img_size"`, `"model_state_dict"`, and `"best_val_acc"`.
  - `training_metrics.json`: Full training log (8 epochs) and per-class precision/recall/F1/support across all 10,709 official test images.

---

## 8. API Reference (`src/app.py`)

| Method | Endpoint | Purpose | Response / Behavior |
|---|---|---|---|
| `GET` | `/` | Serve web UI | Returns `static/index.html` (`FileResponse`) |
| `GET` | `/api/health` | Service readiness | JSON with `status`, `brand` (`"vidhai"`), `model_loaded`, `num_classes`, `test_accuracy`, `architecture` |
| `GET` | `/api/samples` | List sample leaves | JSON `{ "samples": [{ "name", "filename", "url" }, ...] }` |
| `POST` | `/api/analyze` | Classify & annotate leaf | Accepts `file` (`UploadFile`, `image/*`, `<= 15 MB`); returns `prediction`, `top_predictions`, `regions`, `images` (`original`, `annotated`, `heatmap`), `dimensions` |

---

## 9. Observed Model Performance & Per-Class Test Metrics

Recorded in `models/training_metrics.json` from the trained checkpoint:

| Metric | Value |
|---|---|
| Dataset | `mohanty/PlantVillage` (`raw/color` split) |
| Architecture | MobileNetV3-Large (`IMAGENET1K_V2` pretrained) |
| Cap per Class (`max_per_class_cap`) | 200 images |
| Training Images / Augmented Views | 6,392 images / 12,784 feature views |
| Validation Samples | 1,128 images |
| Official Test Samples (`color_test.txt`) | 10,709 images |
| Best Validation Accuracy (Epoch 7) | **98.23%** (`0.9823`) |
| Official Test Accuracy | **97.87%** (`0.9787`) |
| Official Test Macro F1 | **97.46%** (`0.9746`) |
| Official Test Weighted F1 | **97.87%** (`0.9787`) |
| Training Time (CPU) | 37.57 minutes |

### Epoch-by-Epoch Training History

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---:|---:|---:|---:|---:|
| 1 | 0.8280 | 88.65% | 0.5823 | 95.66% |
| 2 | 0.4772 | 98.78% | 0.5218 | 96.54% |
| 3 | 0.4289 | 99.80% | 0.4978 | 97.78% |
| 4 | 0.4072 | 99.97% | 0.4867 | 97.61% |
| 5 | 0.3980 | 100.00% | 0.4803 | 97.78% |
| 6 | 0.3932 | 100.00% | 0.4781 | 98.05% |
| 7 | 0.3905 | 100.00% | 0.4803 | **98.23%** |
| 8 | 0.3889 | 100.00% | 0.4758 | 97.87% |

---

## 10. How to Run Locally

```powershell
# 1. Install dependencies
py -3.13 -m pip install -r requirements.txt

# 2. (Optional) Download the PlantVillage dataset (if data/raw/color is not present)
py -3.13 scripts\download_dataset.py

# 3. (Optional) Retrain or re-evaluate the model
py -3.13 scripts\train_model.py
py -3.13 scripts\evaluate_model.py

# 4. Start the vidhai FastAPI web app
py -3.13 -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

---

## 11. Vercel Serverless Deployment (ONNX Runtime Architecture)

Because PyTorch + Torchvision exceed Vercel's standard **500 MB** Python serverless bundle limit (`1031.80 MB`), the production web inference path was exported to **ONNX Runtime**:

- **`scripts/export_onnx.py`**: Exports `model.features` (`MobileNetV3-Large` convolutional stem up to `features[-1]`) to `models/vidhai_features.onnx` (`11.32 MB`) and saves the `classifier` weights (`w0`, `b0`, `w3`, `b3`), `class_names`, and `img_size` to `models/vidhai_classifier.npz` (`4.89 MB`).
- **`src/annotator.py`**: Uses `onnxruntime.InferenceSession` + NumPy to run inference and compute **mathematically identical Grad-CAM heatmaps** via the exact analytical derivative of `Hardswish` in the classifier head (`max |Δprob| < 6e-7`, `max |Δcam| < 1.3e-5` across all sample leaves), with zero `torch` runtime dependency.
- **`api/index.py` & `vercel.json`**: Exposes `src.app:app` at `/api/index`, rewrites `/(.*)` to `/api/index`, sets `maxDuration: 60`, and excludes `models/vidhai_mobilenetv3.pth` and `data/` via `.vercelignore`.
- **`requirements.txt` vs `requirements-train.txt`**: `requirements.txt` contains only lightweight web/inference packages (`fastapi`, `uvicorn`, `python-multipart`, `onnxruntime`, `opencv-python-headless`, `pillow`, `numpy`); training, dataset download, and ONNX export dependencies live in `requirements-train.txt`.
