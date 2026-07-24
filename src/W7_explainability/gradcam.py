"""Grad-CAM for `WaferCNNSmall`.

Standard Grad-CAM (Selvaraju et al. 2017): backprop the target class's
logit to the last convolutional layer's activations, global-average-pool
the gradients into per-channel weights, and take a weighted sum of the
activation maps — producing a coarse localization heatmap showing which
spatial regions of the wafer the CNN relied on for its prediction. Sized
to the CNN's last conv layer (8x8, given a 64x64 input through 3 stride-2
pools) and upsampled to 64x64 for overlay on the original wafer map.

Only defined when PyTorch is available; `W7_explainability/runner.py`
skips calling this entirely if W6 was skipped.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:  # noqa: BLE001
    TORCH_AVAILABLE = False


def compute_gradcam(model, input_tensor, target_class: int) -> np.ndarray:
    """Return a (H, W) heatmap in [0, 1] for one input tensor (shape (1, C, H, W))."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed — Grad-CAM unavailable.")

    model.eval()
    activations = {}
    gradients = {}

    target_layer = model.gradcam_target_layer

    def forward_hook(_module, _input, output):
        activations["value"] = output.detach()

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        input_tensor = input_tensor.clone().requires_grad_(True)
        logits = model(input_tensor)
        model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        acts = activations["value"][0]     # (C, h, w)
        grads = gradients["value"][0]      # (C, h, w)
        weights = grads.mean(dim=(1, 2))   # (C,)

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32)
        for c in range(acts.shape[0]):
            cam += weights[c] * acts[c]
        cam = F.relu(cam)

        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam
    finally:
        fh.remove()
        bh.remove()
