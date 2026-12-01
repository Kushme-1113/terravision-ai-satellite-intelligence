"""Grad-CAM visual explainability for CNN land-cover predictions."""

from typing import Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import get_gradcam_target_layer


class GradCAM:
    """Gradient-weighted Class Activation Mapping using PyTorch hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_act)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> Tuple[np.ndarray, int]:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np, class_idx

    def close(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def overlay_gradcam(rgb_pil: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] Grad-CAM heatmap onto the input RGB image using a jet-like palette."""
    w, h = rgb_pil.size
    hm = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    hm_norm = np.asarray(hm, dtype=np.float32) / 255.0

    # Simple jet colormap in pure numpy (no matplotlib dependency required at inference)
    r = np.clip(1.5 - np.abs(4.0 * hm_norm - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * hm_norm - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * hm_norm - 1.0), 0, 1)
    color_map = np.stack([r, g, b], axis=-1) * 255.0

    img_arr = np.asarray(rgb_pil.convert("RGB"), dtype=np.float32)
    blended = np.clip((1.0 - alpha) * img_arr + alpha * color_map, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
