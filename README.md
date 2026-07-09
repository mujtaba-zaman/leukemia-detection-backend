<!--
Hugging Face Spaces metadata (used when this repo is pushed to a Space).
Ignored by GitHub's Markdown renderer.
-->
---
title: Leukemia Detection Backend
emoji: 🩸
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Leukemia Classifier (FYP)

Final-year project for classifying peripheral blood smear images into leukemia-related categories using **transfer learning** with **EfficientNet-B0** (PyTorch). This repository includes **training scripts**, a **FastAPI inference service** with **Grad-CAM** heatmaps, and **upload validation** to reduce low-quality or out-of-distribution inputs.

## What the system does

- **Classes** (see `class_names.txt` at the repo root): typically `ALL Train`, `AML Train`, `CLL Train`, `CML Train`, `H Train` (healthy). The API maps these to short labels: **ALL**, **AML**, **CLL**, **CML**, **Healthy**.
- **Model file**: `leukemia_classifier.pth` (state dict) must live in the **repository root** (same folder as `class_names.txt`). The API loads this path automatically.
- **Explainability**: `POST /predict` returns a **Grad-CAM** overlay URL under `/outputs/…` so clients can show where the model looked in the image.

## Repository layout

| Path | Purpose |
|------|---------|
| `train_leukemia_classifier.py` | Train on a local machine; expects `train/` and `test/` under a configured `DATA_DIR`. |
| `train_kaggle.py` | Same pipeline adapted for **Kaggle** (paths and output under `/kaggle/working`). |
| `leukemia_classifier.pth` | Trained weights (you generate this; not committed if large). |
| `class_names.txt` | One class name per line, **same order** as the classifier head at training time. |
| `api/main.py` | FastAPI app: health, upload, predict, static files for uploads and heatmaps. |
| `api/grad_cam.py` | Grad-CAM overlay generation. |
| `api/image_validation.py` | Heuristic + softmax gates before accepting a prediction. |
| `api/requirements.txt` | Python dependencies for the API only. |

## Prerequisites

- **Python 3.10+** recommended.
- **PyTorch**: install a build that matches your OS and optional **CUDA** from [pytorch.org](https://pytorch.org) if you use a GPU.
- For **training** (not listed in `api/requirements.txt`), you typically need: `torch`, `torchvision`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.

## Training the model

### Option A: Local training (`train_leukemia_classifier.py`)

1. Organize your dataset as **ImageFolder** layout:

   ```text
   YourDataset/
     train/
       ALL Train/   *.jpg ...
       AML Train/
       ...
     test/
       ALL Train/
       ...
   ```

2. Edit **`DATA_DIR`** in `train_leukemia_classifier.py` so it points to the folder that contains `train` and `test` (the script uses a Windows path by default; change it to your machine).

3. Install training dependencies (example with pip):

   ```bash
   pip install torch torchvision numpy scikit-learn matplotlib seaborn
   ```

4. Run from the project root:

   ```bash
   cd "D:\FYP-Train Model"
   python train_leukemia_classifier.py
   ```

5. After training, the script saves **`leukemia_classifier.pth`** in the **current working directory**. Copy it to the repo root next to `class_names.txt` if you ran the script elsewhere.

6. Ensure **`class_names.txt`** matches `train_dataset.classes` order. If you only rely on the default file in the repo, it must match how the model was trained.

### Option B: Kaggle (`train_kaggle.py`)

1. Add your dataset in Kaggle and set **`DATA_DIR`** in `train_kaggle.py` to the dataset root that contains `train` and `test`.

2. Run the script in a Kaggle notebook (or copy cells). Outputs are written to **`/kaggle/working/leukemia_classifier.pth`** and **`/kaggle/working/class_names.txt`**.

3. Download those two files and place them in your **local repo root** before running the API.

### Training hyperparameters (both scripts)

- **Batch size**: 16  
- **Epochs**: 15  
- **Learning rate**: `1e-4`  
- **Optimizer**: Adam  
- **Backbone**: EfficientNet-B0 with ImageNet-pretrained weights (local script uses `IMAGENET1K_V1`; Kaggle uses `EfficientNet_B0_Weights.DEFAULT`).

## Running the API

### 1. Place artifacts

At the repository root:

- `leukemia_classifier.pth`
- `class_names.txt` (class order must match training)

### 2. Install API dependencies

```bash
cd "D:\FYP-Train Model\api"
pip install -r requirements.txt
```

If `torch` is not installed correctly for your GPU/CPU, reinstall it using the official PyTorch install command for your platform.

### 3. Start the server

From the **`api`** directory:

```bash
cd "D:\FYP-Train Model\api"
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- **Interactive docs**: [http://localhost:8000/docs](http://localhost:8000/docs)  
- **Health**: `GET http://localhost:8000/health` — returns `status` and `device` (`cuda` or `cpu`).

### 4. Main endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness and device info. |
| `POST` | `/upload` | Multipart image upload; returns a public URL for the stored file under `/uploads/…`. |
| `POST` | `/predict` | Multipart image (`image/png`, `image/jpeg`). Runs validation, inference, Grad-CAM; returns JSON including `predicted_class`, `confidence_score`, `probabilities`, and `heatmap_image_path` (relative path; prepend your API base URL). |

**Example** (curl):

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@path\to\image.jpg"
```

Static files:

- Heatmaps: `http://localhost:8000/outputs/<filename>.jpg`  
- Uploads: `http://localhost:8000/uploads/<filename>`

### 5. Environment variables (optional)

| Variable | Purpose |
|----------|---------|
| `API_PUBLIC_URL` | Base URL returned by `/upload` (default `http://localhost:8000`). Use your LAN or deployed host when a phone or another machine loads images. |
| `CORS_ORIGINS` | Comma-separated origins for CORS (default `*`). |
| `LEUKEMIA_TRAIN_DIR` | If `class_names.txt` is missing, the API can derive class names from this **ImageFolder** root (fallback). |
| **Validation thresholds** | Tunable gates documented in `api/main.py` docstring, e.g. `VALIDATION_MIN_CONFIDENCE`, `VALIDATION_MIN_MARGIN`, `VALIDATION_MAX_ENTROPY`, `VALIDATION_MIN_IMAGE_SIDE`, `VALIDATION_MIN_TEXTURE_MEAN`, `VALIDATION_MAX_NEAR_WHITE`, `VALIDATION_BINARY_MODEL_PATH`. |

Invalid or rejected inputs return **422** with a structured `detail` payload from the validation helpers.

## Tech stack

- **PyTorch** + **torchvision** (EfficientNet-B0)  
- **FastAPI** + **Uvicorn**  
- **Pillow** for image I/O  
- **Grad-CAM** for visualization (`api/grad_cam.py`)

## Notes for your FYP report

- Describe the **dataset** (source, class balance, train/test split).  
- Report **test accuracy**, **confusion matrix**, and **per-class metrics** from the training script output.  
- Explain **why EfficientNet-B0** and **transfer learning** were chosen (accuracy vs. compute on student hardware).  
- For the deployed app, document **API base URL**, **CORS**, and how **Grad-CAM** helps clinicians interpret predictions (not a substitute for diagnosis).

## License and disclaimer

This software is for **educational and research** use. It is **not** a medical device and must **not** be used as the sole basis for clinical decisions.
