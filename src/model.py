"""Multi-backbone transfer-learning classifiers for onion quality grading."""

import torch
import torch.nn as nn
from torchvision import models

from src.config import BACKBONE_CONFIGS, CLASSES, PRETRAINED_DIR


def _load_offline_weights(backbone: nn.Module, backbone_name: str) -> None:
    cfg = BACKBONE_CONFIGS[backbone_name]
    weights_path = PRETRAINED_DIR / cfg["weights_file"]
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state)


def _make_head(in_features: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.25),
        nn.Linear(256, num_classes),
    )


def build_onion_classifier(
    backbone_name: str = "mobilenet_v2",
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
) -> nn.Module:
    """Create a transfer-learning classifier for MobileNetV2, ResNet-18, or EfficientNet-B0."""
    if backbone_name not in BACKBONE_CONFIGS:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    if backbone_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        if pretrained:
            _load_offline_weights(model, backbone_name)
        for idx, layer in enumerate(model.features):
            for param in layer.parameters():
                param.requires_grad = idx >= 10
        model.classifier = _make_head(model.classifier[1].in_features, num_classes)
        return model

    if backbone_name == "resnet18":
        model = models.resnet18(weights=None)
        if pretrained:
            _load_offline_weights(model, backbone_name)
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(("layer3", "layer4", "fc"))
        model.fc = _make_head(model.fc.in_features, num_classes)
        return model

    # efficientnet_b0
    model = models.efficientnet_b0(weights=None)
    if pretrained:
        _load_offline_weights(model, backbone_name)
    for idx, layer in enumerate(model.features):
        for param in layer.parameters():
            param.requires_grad = idx >= 5
    model.classifier = _make_head(model.classifier[1].in_features, num_classes)
    return model


def get_target_conv_layer(model: nn.Module, backbone_name: str) -> nn.Module:
    """Return the final spatial convolutional block for Grad-CAM visualization."""
    if backbone_name in ("mobilenet_v2", "efficientnet_b0"):
        return model.features[-1]
    if backbone_name == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unsupported backbone for Grad-CAM: {backbone_name}")
