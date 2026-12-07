"""Prepare augmented train/val/held-out-test datasets and visual showcase plots."""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.augment import apply_named_augmentation, center_square_crop
from src.config import (
    CLASSES,
    CLASS_DISPLAY,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_GALLERY_DIR,
    SEED,
    SPLIT_CONFIG,
)


def _save_resized(img: Image.Image, path: Path, size: int = 320) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(path, quality=93)


def _generate_heldout_camera_views(img: Image.Image, filename: str) -> list[tuple[Image.Image, str]]:
    """Create realistic procurement camera test captures from an unseen base image."""
    views: list[tuple[Image.Image, str]] = [
        (center_square_crop(img, scale=0.95), "standard_center"),
        (center_square_crop(img, scale=0.80, offset_x=-0.06, offset_y=-0.03), "left_offset_crop"),
        (center_square_crop(img, scale=0.78, offset_x=0.07, offset_y=0.04), "right_offset_crop"),
        (
            ImageEnhance.Brightness(center_square_crop(img, scale=0.90)).enhance(1.24),
            "bright_glare",
        ),
        (
            ImageEnhance.Brightness(center_square_crop(img, scale=0.90)).enhance(0.72),
            "low_light",
        ),
        (
            center_square_crop(img.transpose(Image.FLIP_LEFT_RIGHT), scale=0.88).rotate(
                14, resample=Image.BICUBIC, fillcolor=(244, 243, 238)
            ),
            "flipped_tilted",
        ),
        (
            center_square_crop(img, scale=0.66).filter(ImageFilter.GaussianBlur(radius=1.1)),
            "tight_zoom_blur",
        ),
        (
            ImageEnhance.Contrast(center_square_crop(img, scale=0.85)).enhance(0.75),
            "low_contrast_haze",
        ),
    ]
    # Extra challenging partial/angle views when a class has fewer held-out base images
    if "damaged" in filename:
        views.extend([
            (center_square_crop(img, scale=0.62, offset_x=-0.08, offset_y=0.08), "lower_bulb_crop"),
            (
                ImageEnhance.Color(center_square_crop(img, scale=0.86)).enhance(0.65).rotate(
                    -18, resample=Image.BICUBIC, fillcolor=(244, 243, 238)
                ),
                "desaturated_rotated",
            ),
            (
                ImageEnhance.Brightness(center_square_crop(img, scale=0.74, offset_x=0.05, offset_y=-0.05)).enhance(1.30),
                "overexposed_shoulder",
            ),
            (center_square_crop(img, scale=1.0).rotate(90, expand=True), "sideways_90deg"),
        ])
    return views


def _build_augmentation_showcase(sample_path: Path, out_path: Path) -> None:
    """Create a light-themed 2x3 visual comparison of original vs augmented samples."""
    rng = np.random.default_rng(SEED + 99)
    base = Image.open(sample_path).convert("RGB")
    panels = [(center_square_crop(base, scale=0.95), "Original Sample")]

    seen_labels = set()
    attempts = 0
    while len(panels) < 6 and attempts < 40:
        attempts += 1
        aug_img, label = apply_named_augmentation(base, rng)
        if label not in seen_labels:
            seen_labels.add(label)
            panels.append((aug_img, label))

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), facecolor="#F8FAF7")
    fig.suptitle(
        "Data Augmentation Pipeline — Procurement Camera Variations",
        fontsize=14,
        fontweight="bold",
        color="#1F2937",
        y=0.97,
    )
    for ax, (im, title) in zip(axes.flat, panels):
        ax.imshow(im.resize((320, 320), Image.Resampling.LANCZOS))
        ax.set_title(title, fontsize=11, fontweight="semibold", color="#1E3A2F", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#D1DDD6")
            spine.set_linewidth(1.2)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#F8FAF7")
    plt.close(fig)


def _build_distribution_plot(counts: dict, out_path: Path) -> None:
    """Plot clean light-themed grouped bar chart of Train / Val / Held-Out Test counts."""
    splits = ["train", "val", "test"]
    split_labels = ["Train (Augmented)", "Validation", "Held-Out Test (Unseen)"]
    colors = ["#2E7D32", "#66BB6A", "#D97706"]

    x = np.arange(len(CLASSES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor="#FFFFFF")
    ax.set_facecolor("#FAFBF9")

    for idx, (sp, lbl, col) in enumerate(zip(splits, split_labels, colors)):
        vals = [counts[sp][c] for c in CLASSES]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=lbl, color=col, edgecolor="#FFFFFF", linewidth=1)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#374151",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_DISPLAY[c] for c in CLASSES], fontsize=11, fontweight="semibold", color="#1F2937")
    ax.set_ylabel("Image Count", fontsize=10.5, color="#374151")
    ax.set_title("Dataset Split & Class Balance", fontsize=13, fontweight="bold", color="#111827", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#FFFFFF")
    plt.close(fig)


def prepare_datasets(train_per_class: int = 60, val_per_class: int = 15) -> dict:
    """Build processed train, val, and held-out test sets plus sample gallery assets."""
    if PROCESSED_DATA_DIR.exists():
        shutil.rmtree(PROCESSED_DATA_DIR)
    if SAMPLE_GALLERY_DIR.exists():
        shutil.rmtree(SAMPLE_GALLERY_DIR)
    SAMPLE_GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    counts = {"train": {}, "val": {}, "test": {}}
    manifest = {"classes": CLASSES, "split_config": SPLIT_CONFIG, "counts": counts}

    for cls in CLASSES:
        raw_cls_dir = RAW_DATA_DIR / cls
        train_val_files = SPLIT_CONFIG[cls]["train_val"]
        test_files = SPLIT_CONFIG[cls]["test"]

        # Copy clean raw images to static/samples for the web gallery & one-click demo
        for fname in train_val_files + test_files:
            src_file = raw_cls_dir / fname
            if src_file.exists():
                role = "heldout" if fname in test_files else "train"
                dst_sample = SAMPLE_GALLERY_DIR / f"{cls}_{role}_{fname}"
                _save_resized(Image.open(src_file), dst_sample, size=512)

        # Generate train + val from train_val base images only
        train_imgs = [Image.open(raw_cls_dir / f).convert("RGB") for f in train_val_files]
        total_tv = train_per_class + val_per_class
        generated = []
        for idx in range(total_tv):
            base_im = train_imgs[idx % len(train_imgs)]
            aug_im, aug_name = apply_named_augmentation(base_im, rng)
            generated.append((aug_im, aug_name))

        rng.shuffle(generated)
        train_items = generated[:train_per_class]
        val_items = generated[train_per_class:]

        for i, (im, _) in enumerate(train_items):
            _save_resized(im, PROCESSED_DATA_DIR / "train" / cls / f"{cls}_train_{i:03d}.jpg")
        for i, (im, _) in enumerate(val_items):
            _save_resized(im, PROCESSED_DATA_DIR / "val" / cls / f"{cls}_val_{i:03d}.jpg")

        counts["train"][cls] = len(train_items)
        counts["val"][cls] = len(val_items)

        # Held-out test strictly from unseen base photos
        test_counter = 0
        for fname in test_files:
            base_test_im = Image.open(raw_cls_dir / fname).convert("RGB")
            views = _generate_heldout_camera_views(base_test_im, fname)
            # Keep 6 views per file when 2 test files exist, or all 12 when 1 test file exists -> 12/class
            selected_views = views[:6] if len(test_files) >= 2 else views[:12]
            for view_im, tag in selected_views:
                stem = Path(fname).stem
                out_name = f"{stem}__{tag}.jpg"
                _save_resized(view_im, PROCESSED_DATA_DIR / "test" / cls / out_name)
                test_counter += 1
        counts["test"][cls] = test_counter

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # Visual plots
    _build_augmentation_showcase(
        RAW_DATA_DIR / "sprouted" / "sprouted_01.jpg",
        PLOTS_DIR / "augmentation_showcase.png",
    )
    _build_distribution_plot(counts, PLOTS_DIR / "dataset_distribution.png")
    return manifest


if __name__ == "__main__":
    info = prepare_datasets()
    print(json.dumps(info["counts"], indent=2))
