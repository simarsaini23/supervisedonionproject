"""End-to-end SIH training, multi-backbone benchmarking, and XAI evaluation pipeline."""

from src.evaluate import evaluate_all_and_export
from src.prepare_data import prepare_datasets
from src.train import train_all_backbones


def main() -> None:
    print("1/3 Preparing dataset splits & domain augmentations...")
    manifest = prepare_datasets(train_per_class=60, val_per_class=15)
    print("Split counts:", manifest["counts"])

    print("\n2/3 Fine-tuning MobileNetV2, ResNet-18, and EfficientNet-B0...")
    train_all_backbones(epochs=8, batch_size=16, lr=3e-4)

    print("\n3/3 Benchmarking on unseen held-out images & generating Grad-CAM XAI visuals...")
    metrics = evaluate_all_and_export()
    print(
        f"\nChampion: {metrics['champion_display']} | "
        f"Accuracy={metrics['heldout_accuracy']}% | "
        f"Macro F1={metrics['macro_f1']}% | "
        f"Misclassifications={metrics['misclassified_count']}"
    )


if __name__ == "__main__":
    main()
