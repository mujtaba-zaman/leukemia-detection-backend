"""
Pre-inference validation for blood-smear uploads.

Uses several signals (no extra training required):
  - Softmax: min top-1 prob, min margin (top1 − top2), max entropy
  - Heuristics: tiny images, very flat / low texture (common for logos, icons)

Optional binary checkpoint: VALIDATION_BINARY_MODEL_PATH (hook; not loaded by default).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# --- Softmax-based gates (env-tunable) ---
_raw_top = float(os.environ.get("VALIDATION_MIN_CONFIDENCE", "0.78"))
MIN_TOP1_PROBABILITY = min(1.0, max(0.0, _raw_top))

_raw_margin = float(os.environ.get("VALIDATION_MIN_MARGIN", "0.14"))
MIN_MARGIN_TOP1_TOP2 = min(1.0, max(0.0, _raw_margin))

# Entropy of softmax in nats; high = model undecided / spread mass (often OOD).
_raw_ent = float(os.environ.get("VALIDATION_MAX_ENTROPY", "0.95"))
MAX_SOFTMAX_ENTROPY = max(0.01, _raw_ent)

# --- Heuristic gates ---
MIN_SIDE_PX = int(os.environ.get("VALIDATION_MIN_IMAGE_SIDE", "160"))
# Mean grayscale gradient magnitude on 128²; below = nearly flat (solid logos, blank areas)
MIN_TEXTURE_MEAN = float(os.environ.get("VALIDATION_MIN_TEXTURE_MEAN", "2.0"))
# Fraction of near-white pixels (L>245); high = screenshots / logos on white
MAX_NEAR_WHITE_FRACTION = float(os.environ.get("VALIDATION_MAX_NEAR_WHITE", "0.42"))

BINARY_MODEL_PATH: Path | None = None
_p = os.environ.get("VALIDATION_BINARY_MODEL_PATH", "").strip()
if _p:
    BINARY_MODEL_PATH = Path(_p)


def get_validation_threshold() -> float:
    return MIN_TOP1_PROBABILITY


def _entropy_nats(probs: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def softmax_checks(probs_1d: np.ndarray) -> tuple[bool, str, dict[str, float]]:
    """
    Returns (ok, failure_code, metrics).
    failure_code empty string if ok.
    """
    p = np.asarray(probs_1d, dtype=np.float64).ravel()
    if p.size < 2:
        return False, "invalid_probs", {}
    s = p.sum()
    if s <= 0:
        return False, "invalid_probs", {}
    p = p / s
    sorted_p = np.sort(p)[::-1]
    top1 = float(sorted_p[0])
    top2 = float(sorted_p[1])
    margin = top1 - top2
    ent = _entropy_nats(p)
    metrics = {
        "top1_probability": round(top1, 6),
        "margin_top1_top2": round(margin, 6),
        "softmax_entropy_nats": round(ent, 6),
        "min_top1_required": MIN_TOP1_PROBABILITY,
        "min_margin_required": MIN_MARGIN_TOP1_TOP2,
        "max_entropy_allowed": MAX_SOFTMAX_ENTROPY,
    }
    if top1 < MIN_TOP1_PROBABILITY:
        return False, "low_top1_confidence", metrics
    if margin < MIN_MARGIN_TOP1_TOP2:
        return False, "low_top1_top2_margin", metrics
    if ent > MAX_SOFTMAX_ENTROPY:
        return False, "high_prediction_entropy", metrics
    return True, "", metrics


def heuristic_screen_rgb(pil: Image.Image) -> tuple[bool, str, dict[str, float]]:
    """
    Fast checks that often reject logos, icons, and blank slides (not microscopy).
    Returns (ok, failure_code, metrics).
    """
    w, h = pil.size
    side = min(w, h)
    meta: dict[str, float] = {"width": float(w), "height": float(h)}
    if side < MIN_SIDE_PX:
        return False, "image_too_small", meta

    gray = np.asarray(pil.convert("L").resize((128, 128), Image.BILINEAR), dtype=np.float64)
    # Same H×W as `gray` (unlike raw forward differences, which shrink one axis).
    gy_np, gx_np = np.gradient(gray)
    gm = np.hypot(gx_np, gy_np)
    tex = float(gm.mean())
    meta["texture_mean_gradient"] = round(tex, 4)
    meta["min_texture_required"] = MIN_TEXTURE_MEAN
    if tex < MIN_TEXTURE_MEAN:
        return False, "insufficient_texture", meta

    rgb = np.asarray(pil.convert("RGB"), dtype=np.float32)
    # luminance
    y = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    frac_white = float((y > 245.0).mean())
    meta["near_white_pixel_fraction"] = round(frac_white, 4)
    meta["max_near_white_allowed"] = MAX_NEAR_WHITE_FRACTION
    if frac_white > MAX_NEAR_WHITE_FRACTION:
        return False, "dominant_white_background", meta

    return True, "", meta


def validation_error_detail(
    reason: str,
    *,
    softmax_metrics: dict[str, float] | None = None,
    heuristic_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    human = {
        "low_top1_confidence": "The model is not confident enough that this is a blood-smear class.",
        "low_top1_top2_margin": "Class scores are too close; the image may not be a typical smear.",
        "high_prediction_entropy": "The prediction distribution is too uncertain for a reliable smear label.",
        "image_too_small": "Image is too small; upload a higher-resolution microscopy capture.",
        "insufficient_texture": "Image looks too flat or uniform (e.g. logo, icon, solid background).",
        "dominant_white_background": "Too much empty/white area; expected a stained smear field.",
    }
    msg = human.get(
        reason,
        "Image did not pass blood-smear validation.",
    )
    out: dict[str, Any] = {
        "error": "invalid_or_irrelevant_image",
        "reason": reason,
        "message": msg,
        "validation": "multi_check",
    }
    if softmax_metrics:
        out["softmax"] = softmax_metrics
    if heuristic_metrics:
        out["heuristic"] = heuristic_metrics
    return out


def binary_rejection_detail() -> dict[str, Any]:
    return {
        "error": "invalid_blood_smear_image",
        "message": "Binary validation model classified this image as not a valid blood smear.",
        "validation": "binary_model",
    }


def binary_validation_configured() -> bool:
    return BINARY_MODEL_PATH is not None and BINARY_MODEL_PATH.is_file()


def run_binary_validation_if_available(
    _input_batch: Any,
    _pil_image: Any = None,
) -> bool | None:
    if not binary_validation_configured():
        return None
    return None
