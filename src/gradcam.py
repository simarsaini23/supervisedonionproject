"""Pure-PyTorch Grad-CAM visual explainability for onion defect localization."""

import matplotlib
import numpy as np
import torch
from PIL import Image

from src.augment import get_eval_tensor_transforms
from src.config import IMAGE_SIZE
from src.model import get_target_conv_layer


def generate_gradcam_overlay(
    image: Image.Image,
    model: torch.nn.Module,
    backbone_name: str,
    target_class_idx: int,
    device: torch.device,
    output_size: int = 320,
    alpha: float = 0.42,
) -> Image.Image:
    """Compute Grad-CAM heatmap for target_class_idx and overlay onto the RGB image."""
    target_layer = get_target_conv_layer(model, backbone_name)
    activations = []
    gradients = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    # Temporarily enable grad for backbone conv features so backward populates gradients
    prev_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(True)

    try:
        tensor = get_eval_tensor_transforms()(image.convert("RGB")).unsqueeze(0).to(device)
        tensor.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        score = logits[0, target_class_idx]
        score.backward()

        act = activations[0][0]   # [C, H, W]
        grad = gradients[0][0]    # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (output_size, output_size), Image.Resampling.BILINEAR
        )
        cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

        cmap = matplotlib.colormaps["turbo"]
        heatmap_rgb = (cmap(cam_norm)[..., :3] * 255.0).astype(np.float32)

        base_rgb = np.asarray(
            image.convert("RGB").resize((output_size, output_size), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        blended = np.clip((1.0 - alpha) * base_rgb + alpha * heatmap_rgb, 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
        for p, flag in zip(model.parameters(), prev_flags):
            p.requires_grad_(flag)
