"""
Leukemia classifier API (FastAPI).

Run from repo root:
  cd api
  pip install -r requirements.txt
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

React example (fetch):
  const fd = new FormData();
  fd.append("file", fileBlob);
  fetch("http://localhost:8000/predict", { method: "POST", body: fd });

Validation (env):
  VALIDATION_MIN_CONFIDENCE — min top-1 prob, default 0.78
  VALIDATION_MIN_MARGIN — min (top1 − top2), default 0.14
  VALIDATION_MAX_ENTROPY — max softmax entropy (nats), default 0.95
  VALIDATION_MIN_IMAGE_SIDE — min width/height px, default 160
  VALIDATION_MIN_TEXTURE_MEAN — min mean gradient on preview, default 2.0
  VALIDATION_MAX_NEAR_WHITE — max fraction of near-white pixels, default 0.42
  VALIDATION_BINARY_MODEL_PATH — optional binary checkpoint (hook not implemented)
"""
from __future__ import annotations

import io
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from torchvision import models

from grad_cam import generate_grad_cam_overlay, save_heatmap_jpeg
from image_validation import (
    binary_rejection_detail,
    heuristic_screen_rgb,
    run_binary_validation_if_available,
    softmax_checks,
    validation_error_detail,
)

# Project root = parent of this folder (where .pth and class_names.txt live)
API_DIR = Path(__file__).resolve().parent
ROOT = API_DIR.parent
UPLOAD_DIR = API_DIR / "uploaded_images"
OUTPUT_DIR = API_DIR / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Browser must load saved images; match the host you use in the React app (.env).
API_PUBLIC_URL = os.environ.get("API_PUBLIC_URL", "http://localhost:8000").rstrip("/")
MODEL_PATH = ROOT / "leukemia_classifier.pth"
CLASS_NAMES_PATH = ROOT / "class_names.txt"
TRAIN_DIR = os.environ.get("LEUKEMIA_TRAIN_DIR", "").strip() or None

_KAGGLE_FALLBACK = [
    "ALL Train",
    "AML Train",
    "CLL Train",
    "CML Train",
    "H Train",
]

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model: nn.Module | None = None
_classes: list[str] = []
_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def _load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.is_file():
        text = CLASS_NAMES_PATH.read_text(encoding="utf-8")
        return [line.strip() for line in text.splitlines() if line.strip()]
    if TRAIN_DIR and os.path.isdir(TRAIN_DIR):
        from torchvision import datasets

        ds = datasets.ImageFolder(root=TRAIN_DIR, transform=transforms.ToTensor())
        return ds.classes
    return list(_KAGGLE_FALLBACK)


def _load_state_dict(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model() -> None:
    global _model, _classes
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    _classes = _load_class_names()
    n = len(_classes)
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n)
    state = _load_state_dict(MODEL_PATH, _device)
    model.load_state_dict(state)
    model = model.to(_device)
    model.eval()
    _model = model


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield
    global _model
    _model = None


app = FastAPI(title="Leukemia Classifier API", lifespan=lifespan)

_cors = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictResponse(BaseModel):
    """Primary contract (Leukemia Detection System API)."""

    predicted_class: str
    """Short label: ALL, AML, CLL, CML, Healthy."""
    confidence_score: float
    """Top-1 softmax probability as percentage (0–100)."""
    heatmap_image_path: str
    """URL path served under /outputs/… (prepend API base in clients)."""

    prediction: str = Field(..., description="Raw class name from training (e.g. AML Train).")
    class_index: int
    confidence: float = Field(..., description="Same as confidence_score (backward compatible).")
    probabilities: dict[str, float] = Field(
        ...,
        description="Per-class softmax probability as percentage (0–100), keys = training class names.",
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "device": str(_device)}


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)) -> dict[str, str]:
    """Save image to disk and return a public URL (served under /uploads/…)."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Expected an image file (e.g. image/jpeg, image/png).",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    ext = ".jpg"
    ct = file.content_type.split(";")[0].strip().lower()
    if ct == "image/png":
        ext = ".png"
    elif ct in ("image/jpeg", "image/jpg"):
        ext = ".jpg"
    name = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOAD_DIR / name
    dest.write_bytes(raw)

    public = f"{API_PUBLIC_URL}/uploads/{name}"
    return {"url": public, "imageUrl": public}


def _training_label_to_short(raw: str) -> str:
    u = raw.strip().upper()
    if u.startswith("ALL"):
        return "ALL"
    if u.startswith("AML"):
        return "AML"
    if u.startswith("CLL"):
        return "CLL"
    if u.startswith("CML"):
        return "CML"
    if u.startswith("H ") or u == "H" or u.startswith("H TRAIN") or u.startswith("HEALTHY"):
        return "Healthy"
    return raw.strip() or "Healthy"


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    ct = (file.content_type or "").split(";")[0].strip().lower()
    if ct not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Supported formats: PNG, JPG, JPEG.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Missing or empty image file.")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e

    ok_h, reason_h, meta_h = heuristic_screen_rgb(img)
    if not ok_h:
        raise HTTPException(
            status_code=422,
            detail=validation_error_detail(reason_h, heuristic_metrics=meta_h),
        )

    x = _transform(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, 1)

    bin_out = run_binary_validation_if_available(x, img)
    if bin_out is False:
        raise HTTPException(status_code=422, detail=binary_rejection_detail())

    ok_s, reason_s, meta_s = softmax_checks(probs[0].detach().cpu().numpy())
    if not ok_s:
        raise HTTPException(
            status_code=422,
            detail=validation_error_detail(reason_s, softmax_metrics=meta_s),
        )

    max_prob = float(conf.item())

    idx = int(pred.item())
    names = _classes
    if idx < 0 or idx >= len(names):
        raise HTTPException(status_code=500, detail="Invalid class index from model.")

    prob_list = probs[0].cpu().tolist()
    probabilities = {names[i]: round(prob_list[i] * 100, 4) for i in range(len(names))}
    conf_pct = round(max_prob * 100, 4)
    raw_label = names[idx]
    short_class = _training_label_to_short(raw_label)

    x_grad = _transform(img).unsqueeze(0).to(_device)
    _model.eval()
    try:
        with torch.enable_grad():
            overlay_np = generate_grad_cam_overlay(_model, x_grad, idx, img)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Grad-CAM heatmap generation failed: {e}",
        ) from e

    heat_name = f"heatmap_{uuid.uuid4().hex}.jpg"
    heat_path = OUTPUT_DIR / heat_name
    save_heatmap_jpeg(overlay_np, heat_path)
    heatmap_public_path = f"/outputs/{heat_name}"

    return PredictResponse(
        predicted_class=short_class,
        confidence_score=conf_pct,
        heatmap_image_path=heatmap_public_path,
        prediction=raw_label,
        class_index=idx,
        confidence=conf_pct,
        probabilities=probabilities,
    )


app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads",
)
