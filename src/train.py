"""Train and benchmark multiple transfer-learning backbones on onion grading."""

import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.augment import get_eval_tensor_transforms, get_train_tensor_transforms
from src.config import (
    BACKBONE_CONFIGS,
    CLASSES,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    SEED,
)
from src.model import build_onion_classifier
from src.predict import get_checkpoint_path, get_device


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _plot_training_curves(history: dict, title_prefix: str, out_path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor="#FFFFFF")

    for ax in (ax1, ax2):
        ax.set_facecolor("#FAFBF9")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.plot(epochs, history["train_loss"], marker="o", lw=2.2, color="#2E7D32", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", lw=2.2, color="#D97706", label="Validation Loss")
    ax1.set_title(f"{title_prefix} — Cross-Entropy Loss", fontsize=12, fontweight="bold", color="#111827")
    ax1.set_xlabel("Epoch", color="#374151")
    ax1.set_ylabel("Loss", color="#374151")
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", lw=2.2, color="#2E7D32", label="Train Accuracy")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", lw=2.2, color="#0284C7", label="Validation Accuracy")
    ax2.set_title(f"{title_prefix} — Accuracy (%)", fontsize=12, fontweight="bold", color="#111827")
    ax2.set_xlabel("Epoch", color="#374151")
    ax2.set_ylabel("Accuracy (%)", color="#374151")
    ax2.set_ylim(0, 105)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#FFFFFF")
    plt.close(fig)


def train_backbone(
    backbone_name: str = "mobilenet_v2",
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 3e-4,
) -> dict:
    """Fine-tune one backbone and save its best validation checkpoint."""
    set_seed()
    device = get_device()

    train_ds = ImageFolder(PROCESSED_DATA_DIR / "train", transform=get_train_tensor_transforms())
    val_ds = ImageFolder(PROCESSED_DATA_DIR / "val", transform=get_eval_tensor_transforms())
    assert train_ds.classes == CLASSES, f"Unexpected class ordering: {train_ds.classes}"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    targets = np.array(train_ds.targets)
    class_counts = np.bincount(targets, minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor(class_counts.sum() / (len(CLASSES) * class_counts), device=device)

    model = build_onion_classifier(
        backbone_name=backbone_name,
        num_classes=len(CLASSES),
        pretrained=True,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "backbone": backbone_name,
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "device": str(device),
    }
    best_val_loss = float("inf")
    best_val_acc = 0.0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = get_checkpoint_path(backbone_name)

    print(f"\n--- Fine-tuning {BACKBONE_CONFIGS[backbone_name]['display']} on {device} ---")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * imgs.size(0)
            tr_correct += (logits.argmax(dim=1) == labels).sum().item()
            tr_total += imgs.size(0)

        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                va_loss += loss.item() * imgs.size(0)
                va_correct += (logits.argmax(dim=1) == labels).sum().item()
                va_total += imgs.size(0)

        tr_loss /= tr_total
        va_loss /= va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))

        print(
            f"[{backbone_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.1f}% | "
            f"val_loss={va_loss:.4f} val_acc={va_acc*100:.1f}%"
        )

        if va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc = va_acc
            best_val_loss = va_loss
            torch.save(
                {
                    "backbone": backbone_name,
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                ckpt_path,
            )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / f"training_history_{backbone_name}.json", "w") as f:
        json.dump(history, f, indent=2)

    return history


def train_all_backbones(epochs: int = 8, batch_size: int = 16, lr: float = 3e-4) -> dict:
    """Train MobileNetV2, ResNet-18, and EfficientNet-B0 and return histories."""
    histories = {}
    for backbone_name in BACKBONE_CONFIGS:
        histories[backbone_name] = train_backbone(
            backbone_name=backbone_name,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
    return histories


def export_champion_training_plot(champion_backbone: str) -> None:
    hist_path = OUTPUTS_DIR / f"training_history_{champion_backbone}.json"
    with open(hist_path) as f:
        history = json.load(f)
    with open(OUTPUTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    _plot_training_curves(
        history,
        BACKBONE_CONFIGS[champion_backbone]["display"],
        PLOTS_DIR / "training_curves.png",
    )


if __name__ == "__main__":
    train_all_backbones()
