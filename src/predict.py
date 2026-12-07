"""Shared multi-backbone inference & Grad-CAM utilities for evaluation and Flask APIs."""

import time
import uuid
from pathlib import Path

import torch
from PIL import Image

from src.augment import get_eval_tensor_transforms
from src.config import (
    BACKBONE_CONFIGS,
    CLASSES,
    CLASS_DISPLAY,
    GRADCAM_DIR,
    MODELS_DIR,
    PROCUREMENT_ACTION,
    REVIEW_CONFIDENCE_THRESHOLD,
)
from src.gradcam import generate_gradcam_overlay
from src.model import build_onion_classifier


def get_device() -> torch.device:
    """Select best available compute device (MPS on Apple Silicon, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_checkpoint_path(backbone_name: str) -> Path:
    cfg = BACKBONE_CONFIGS[backbone_name]
    return MODELS_DIR / cfg["checkpoint"]


def load_trained_model(backbone_name: str = "mobilenet_v2", device: torch.device | None = None):
    """Load trained transfer-learning checkpoint for the requested backbone."""
    device = device or get_device()
    checkpoint_path = get_checkpoint_path(backbone_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classes = checkpoint.get("classes", CLASSES)

    model = build_onion_classifier(
        backbone_name=backbone_name,
        num_classes=len(classes),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes, device


def predict_image(
    image: Image.Image,
    model,
    classes: list[str],
    device: torch.device,
    backbone_name: str = "mobilenet_v2",
    with_gradcam: bool = False,
) -> dict:
    """Run single-image quality grading with optional Grad-CAM localization overlay."""
    transform = get_eval_tensor_transforms()
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    pred_class = classes[pred_idx]
    pred_conf = probs[pred_idx] * 100.0

    result = {
        "backbone": backbone_name,
        "backbone_display": BACKBONE_CONFIGS[backbone_name]["display"],
        "predicted_class": pred_class,
        "predicted_label": CLASS_DISPLAY.get(pred_class, pred_class.title()),
        "confidence": round(pred_conf, 2),
        "needs_manual_review": pred_conf < REVIEW_CONFIDENCE_THRESHOLD,
        "review_threshold": REVIEW_CONFIDENCE_THRESHOLD,
        "latency_ms": round(latency_ms, 2),
        "action": PROCUREMENT_ACTION.get(pred_class, ""),
        "probabilities": {
            cls: round(prob * 100.0, 2) for cls, prob in zip(classes, probs)
        },
    }

    if with_gradcam:
        GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
        cam_img = generate_gradcam_overlay(
            image=image,
            model=model,
            backbone_name=backbone_name,
            target_class_idx=pred_idx,
            device=device,
        )
        cam_name = f"cam_{backbone_name}_{uuid.uuid4().hex[:10]}.jpg"
        cam_img.save(GRADCAM_DIR / cam_name, quality=92)
        result["gradcam_url"] = f"/static/gradcam/{cam_name}"

    return result
