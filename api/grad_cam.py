"""
Grad-CAM for EfficientNet-B0: hooks on the last block of `model.features`,
backward for the predicted class, CAM upsampled and overlaid on the original image.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


def _jet_rgb(x: np.ndarray) -> np.ndarray:
    """OpenCV-style jet colormap, x in [0,1] → float HxWx3 in [0,1]."""
    x = np.clip(x.astype(np.float64), 0.0, 1.0)
    r = np.clip(1.5 * np.abs(x * 4.0 - 3.0) - 0.75, 0.0, 1.0)
    g = np.clip(1.5 - np.abs(x * 4.0 - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(x * 4.0 - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _jet_overlay(rgb: np.ndarray, cam_01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """rgb: uint8 HxWx3, cam_01: float HxW in [0,1]."""
    jet = (_jet_rgb(cam_01) * 255.0).astype(np.uint8)
    blend = (alpha * jet.astype(np.float32) + (1.0 - alpha) * rgb.astype(np.float32)).clip(0, 255).astype(
        np.uint8
    )
    return blend


def generate_grad_cam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    original_rgb: Image.Image,
) -> np.ndarray:
    """Returns overlay uint8 HxWx3 (JPEG-ready). Hooks last block of `model.features`."""
    target_layer = model.features[-1]

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_m: nn.Module, _grad_in: tuple, grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad(set_to_none=True)
    try:
        out = model(input_tensor)
        score = out[0, target_class_idx]
        score.backward()
    finally:
        h1.remove()
        h2.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

    act = activations[0]
    grad = gradients[0]
    # weights: global average of gradient per channel (Grad-CAM)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam.squeeze(0).squeeze(0)

    cam_np = cam.detach().cpu().numpy()
    cmin, cmax = float(cam_np.min()), float(cam_np.max())
    if cmax - cmin < 1e-8:
        cam_np = np.zeros_like(cam_np)
    else:
        cam_np = (cam_np - cmin) / (cmax - cmin)

    _h, w_img = original_rgb.size[1], original_rgb.size[0]
    cam_t = torch.from_numpy(cam_np).float().unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam_t, size=(_h, w_img), mode="bilinear", align_corners=False)
    cam_up = cam_up.squeeze().numpy().astype(np.float32)
    cam_up = np.clip(cam_up, 0.0, 1.0)

    rgb = np.asarray(original_rgb.convert("RGB"), dtype=np.uint8)
    overlay = _jet_overlay(rgb, cam_up, alpha=0.48)
    return overlay


def save_heatmap_jpeg(arr_hwc_uint8: np.ndarray, path) -> None:
    Image.fromarray(arr_hwc_uint8).convert("RGB").save(path, format="JPEG", quality=92)
