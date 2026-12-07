"""Central configuration for Onion Procurement Quality Grading (SIH Edition)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
PRETRAINED_WEIGHTS_PATH = PRETRAINED_DIR / "mobilenet_v2-b0353104.pth"
BEST_MODEL_PATH = MODELS_DIR / "onion_mobilenet_v2.pt"

OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
PLOTS_DIR = STATIC_DIR / "plots"
MISCLASSIFIED_DIR = STATIC_DIR / "misclassified"
UPLOADS_DIR = STATIC_DIR / "uploads"
GRADCAM_DIR = STATIC_DIR / "gradcam"
SAMPLE_GALLERY_DIR = STATIC_DIR / "samples"

CLASSES = ["acceptable", "damaged", "sprouted"]
CLASS_DISPLAY = {
    "acceptable": "Acceptable",
    "damaged": "Damaged",
    "sprouted": "Sprouted",
}
PROCUREMENT_ACTION = {
    "acceptable": "ACCEPT LOT — Firm, intact skin; meets Grade-A procurement standard.",
    "damaged": "REJECT — Mechanical damage, bruising, or rot detected; risk of spoilage.",
    "sprouted": "SEGREGATE / REJECT — Active sprouting detected; reduced storage shelf life.",
}

BACKBONE_CONFIGS = {
    "mobilenet_v2": {
        "display": "MobileNetV2 (Edge Mandi)",
        "weights_file": "mobilenet_v2-b0353104.pth",
        "checkpoint": "onion_mobilenet_v2.pt",
        "target_profile": "Edge / Mobile Handheld",
    },
    "resnet18": {
        "display": "ResNet-18 (Residual CNN)",
        "weights_file": "resnet18-f37072fd.pth",
        "checkpoint": "onion_resnet18.pt",
        "target_profile": "Gate Workstation",
    },
    "efficientnet_b0": {
        "display": "EfficientNet-B0 (Compound)",
        "weights_file": "efficientnet_b0_rwightman-7f5810bc.pth",
        "checkpoint": "onion_efficientnet_b0.pt",
        "target_profile": "Balanced High-Precision",
    },
}

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42
REVIEW_CONFIDENCE_THRESHOLD = 75.0

# Strictly disjoint base-photo split: held-out test photos are never seen in train or val.
SPLIT_CONFIG = {
    "acceptable": {
        "train_val": ["acceptable_01.jpg", "acceptable_03.jpg", "acceptable_04.jpg"],
        "test": ["acceptable_02.jpg", "acceptable_05.jpg"],
    },
    "damaged": {
        "train_val": ["damaged_01.jpg", "damaged_02.jpg"],
        "test": ["damaged_03.jpg"],
    },
    "sprouted": {
        "train_val": ["sprouted_01.jpg", "sprouted_02.jpg", "sprouted_04.jpg"],
        "test": ["sprouted_03.jpg", "sprouted_05.jpg"],
    },
}
