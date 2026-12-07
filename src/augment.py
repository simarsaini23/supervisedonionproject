"""Domain-specific image augmentation transforms for onion procurement grading."""

from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import torchvision.transforms as T
from torchvision.transforms import functional as TF

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_train_tensor_transforms() -> T.Compose:
    """PyTorch training transforms applied on-the-fly during epochs."""
    return T.Compose([
        T.Resize((IMAGE_SIZE + 24, IMAGE_SIZE + 24)),
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=20),
        T.ColorJitter(brightness=0.22, contrast=0.20, saturation=0.18, hue=0.03),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_tensor_transforms() -> T.Compose:
    """Deterministic preprocessing transform for validation, held-out test, and demo upload."""
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def center_square_crop(img: Image.Image, scale: float = 1.0, offset_x: float = 0.0, offset_y: float = 0.0) -> Image.Image:
    """Crop a square region around center with optional scale and fractional shift."""
    w, h = img.size
    side = int(min(w, h) * scale)
    cx = int(w * (0.5 + offset_x))
    cy = int(h * (0.5 + offset_y))
    left = max(0, min(w - side, cx - side // 2))
    top = max(0, min(h - side, cy - side // 2))
    return img.crop((left, top, left + side, top + side))


def apply_named_augmentation(img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, str]:
    """Apply a realistic procurement camera augmentation and return (image, label)."""
    choice = int(rng.integers(0, 6))
    w, h = img.size

    if choice == 0:
        # Horizontal flip + mild rotation
        out = img.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() > 0.3 else img.copy()
        angle = float(rng.uniform(-22, 22))
        out = out.rotate(angle, resample=Image.BICUBIC, fillcolor=(244, 243, 238))
        out = center_square_crop(out, scale=float(rng.uniform(0.80, 0.96)))
        return out, "Rotation & Flip"

    if choice == 1:
        # Random zoom / off-center belt crop
        scale = float(rng.uniform(0.68, 0.92))
        ox = float(rng.uniform(-0.08, 0.08))
        oy = float(rng.uniform(-0.08, 0.08))
        out = center_square_crop(img, scale=scale, offset_x=ox, offset_y=oy)
        return out, "Scale & Framing Crop"

    if choice == 2:
        # Lighting & warehouse exposure jitter
        out = center_square_crop(img, scale=float(rng.uniform(0.84, 0.98)))
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.76, 1.26)))
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.82, 1.24)))
        out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.85, 1.18)))
        return out, "Exposure & Color Jitter"

    if choice == 3:
        # Perspective / affine tilt simulating conveyor camera angle
        crop = center_square_crop(img, scale=0.92)
        angle = float(rng.uniform(-16, 16))
        shear = (float(rng.uniform(-8, 8)), float(rng.uniform(-8, 8)))
        out = TF.affine(
            crop,
            angle=angle,
            translate=(int(rng.uniform(-14, 14)), int(rng.uniform(-14, 14))),
            scale=float(rng.uniform(0.88, 1.06)),
            shear=shear,
            fill=(244, 243, 238),
        )
        return out, "Affine Camera Tilt"

    if choice == 4:
        # Mild conveyor motion / focus blur + brightness shift
        out = center_square_crop(img, scale=float(rng.uniform(0.78, 0.95)))
        if rng.random() > 0.5:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.6, 1.6))))
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.88, 1.15)))
        return out, "Conveyor Motion Blur"

    # Choice 5: Sharpness + slight shadow / warm tint shift
    out = center_square_crop(img, scale=float(rng.uniform(0.76, 0.96)))
    out = ImageEnhance.Sharpness(out).enhance(float(rng.uniform(1.1, 1.8)))
    arr = np.asarray(out, dtype=np.float32)
    tint = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.96, 1.04), rng.uniform(0.92, 1.04)], dtype=np.float32)
    arr = np.clip(arr * tint, 0, 255).astype(np.uint8)
    return Image.fromarray(arr), "White-Balance Shift"
