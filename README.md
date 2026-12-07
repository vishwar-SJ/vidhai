# vidhai — Plant Leaf Disease Detection System

**vidhai** is an image classification and visual lesion-annotation web application that identifies plant leaf diseases using deep learning, highlights affected leaf regions on the uploaded image, and provides clear symptoms, pathogen details, and preventive measures.

---

## 1. Where the Dataset Comes From

- **Dataset**: **PlantVillage** (RGB Color Split — 54,305 leaf images across **38 classes**, covering **14 crop species** with 26 diseased classes and 12 healthy classes).
- **Source**: Downloaded programmatically from the public Hugging Face mirror [`mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage) (identical to the PlantVillage dataset popularized on Kaggle, originally published by Hughes & Salathé / spMohanty).
- **Official Splits Included**:
  - `splits/color_train.txt`: 43,596 images
  - `splits/color_test.txt`: 10,709 images
- **Download Script**: [`scripts/download_dataset.py`](scripts/download_dataset.py) downloads `splits/color_train.txt`, `splits/color_test.txt`, and `data.zip`, extracts only the `raw/color/` images into `data/raw/color/`, and removes the temporary zip archive afterward.

---

## 2. Model Used & Why This Model

- **Architecture**: **MobileNetV3-Large** (`torchvision.models.mobilenet_v3_large`) initialized with **ImageNet-1K V2** pretrained weights (`IMAGENET1K_V2`), with the final linear head (`model.classifier[3]`, 1280 → 38) adapted to the 38 PlantVillage classes.
- **Why MobileNetV3-Large**:
  1. **High Accuracy with Low Compute**: Combines depthwise-separable convolutions, Squeeze-and-Excitation (SE) channel attention, and Hard-Swish activations (~5.4M total parameters), capturing fine foliar textures (rust pustules, concentric blight rings, powdery mildew, mosaic mottling) accurately without heavy ResNet/VGG overhead.
  2. **Fast Real-Time CPU Inference**: Runs classification + Grad-CAM annotation in tens of milliseconds on standard CPU hardware, so the **vidhai** website responds immediately without requiring a GPU server.
  3. **Explainable Spatial Feature Map**: The final convolutional block (`model.features[-1]`) outputs a `960 × 7 × 7` spatial tensor before global pooling, enabling **Grad-CAM** heatmaps and bounding-box lesion annotation directly from the trained classifier.

---

## 3. How the Model Was Trained

Training is implemented in [`scripts/train_model.py`](scripts/train_model.py):

1. **Class-Balanced Sampling & Splitting**:
   - The official `color_train.txt` set is heavily imbalanced (120 to 4,527 images per class). Each class was capped at up to **200 images** (`7,520` total images), preserving 100% of smaller classes, and split 85/15 (stratified) into **6,392 training images** and **1,128 validation images**.
   - The official `color_test.txt` (**10,709 images**) remained completely untouched for final evaluation.
2. **Preprocessing & Augmentation**:
   - Deterministic evaluation transform: resize to `224 × 224` and normalize with ImageNet mean/std.
   - Training extracts two views per training image (**12,784 feature maps**): one clean view plus one augmented view (`RandomResizedCrop`, horizontal/vertical flips, `±20°` rotation, and `ColorJitter`), plus random 2D spatial flips during epochs.
3. **2-Stage Transfer Learning**:
   - Pretrained convolutional stem `features[:15]` was run once to cache `(160, 7, 7)` spatial feature maps.
   - Upper convolutional blocks `features[15:]` (including `features[16]`, the Grad-CAM target layer) and `classifier` were fine-tuned for **8 epochs** using **AdamW**, **CosineAnnealingLR**, and **CrossEntropyLoss** (`label_smoothing=0.05`).

### Observed Training & Evaluation Metrics

| Metric | Value |
|---|---|
| Best Validation Accuracy (Epoch 7) | **98.23%** |
| Official Test Accuracy (`10,709` images) | **97.87%** |
| Official Test Macro F1 | **97.46%** |
| Official Test Weighted F1 | **97.87%** |
| Training Duration (CPU, 6 threads) | 37.57 minutes |

Full per-epoch history and per-class precision/recall/F1 scores are saved in [`models/training_metrics.json`](models/training_metrics.json).

---

## 4. Where the Code Lives

| Path | Purpose |
|---|---|
| [`scripts/download_dataset.py`](scripts/download_dataset.py) | Downloads PlantVillage splits and extracts `raw/color/` images |
| [`scripts/train_model.py`](scripts/train_model.py) | Trains MobileNetV3-Large and evaluates on `color_test.txt` |
| [`scripts/evaluate_model.py`](scripts/evaluate_model.py) | Standalone evaluator for saved checkpoints |
| [`src/model.py`](src/model.py) | Model builder, preprocessing transforms, Grad-CAM target layer, checkpoint loader |
| [`src/disease_info.py`](src/disease_info.py) | Structured pathology database for all 38 classes (symptoms, pathogen, severity, preventive measures, treatment) |
| [`src/annotator.py`](src/annotator.py) | Runs inference, computes Grad-CAM, extracts lesion bounding boxes, and renders annotated & heatmap images |
| [`src/app.py`](src/app.py) | FastAPI backend serving **vidhai** UI and `/api/health`, `/api/samples`, `/api/analyze` |
| [`static/index.html`](static/index.html) | **vidhai** web frontend HTML structure |
| [`static/styles.css`](static/styles.css) | Clean botanical UI styling and scan-beam animation |
| [`static/app.js`](static/app.js) | Upload/drag-drop, sample scanning, view toggles (`Annotated` / `Heatmap` / `Original`), and preventive measures display |
| [`models/vidhai_mobilenetv3.pth`](models/vidhai_mobilenetv3.pth) | Trained PyTorch checkpoint |
| [`models/training_metrics.json`](models/training_metrics.json) | Saved training & test evaluation metrics |

---

## 5. How It Works End-to-End

1. **Image Upload**: The user uploads or drops a leaf photo (or clicks a sample leaf) on the **vidhai** homepage.
2. **Preprocessing & Classification**: `src/app.py` sends the image bytes to `analyze_leaf_image()` in `src/annotator.py`, which resizes and normalizes the leaf image (`224 × 224`) and predicts probabilities across the 38 PlantVillage classes using MobileNetV3-Large.
3. **Grad-CAM Localization & Lesion Annotation**:
   - Gradients of the top predicted class score are backpropagated to `model.features[-1]` to compute a normalized `[0, 1]` Grad-CAM spatial attention map.
   - If a disease is predicted, progressive thresholding + OpenCV morphological contour extraction (`cv2.findContours` / `cv2.boundingRect`) isolates up to the top 5 affected regions, draws high-contrast bounding boxes with labels and warm lesion highlighting onto the leaf image, and also generates a full Grad-CAM heatmap overlay.
   - If the leaf is predicted **Healthy**, a green inspection frame and healthy badge are rendered without false disease boxes.
4. **Preventive Measures & Display**: `src/disease_info.py` supplies the disease summary, pathogen name/type, severity, symptoms, preventive measures, and management steps, all rendered cleanly in the **vidhai** UI with `Annotated`, `Heatmap`, and `Original` view tabs and a downloadable annotated image.

---

## 6. Running vidhai Locally

```powershell
# 1. Install dependencies
py -3.13 -m pip install -r requirements.txt

# 2. (Optional) Re-download dataset and re-train model
py -3.13 scripts\download_dataset.py
py -3.13 scripts\train_model.py

# 3. Start the vidhai web application
py -3.13 -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to use **vidhai**.
