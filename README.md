# Onion Procurement Quality Grading — SIH Smart Mandi AI System

## Problem Statement
Replace subjective visual grading at agricultural procurement centres (APMC/NAFED mandis) with an automated, explainable **transfer-learning image classifier** distinguishing **Acceptable**, **Damaged**, and **Sprouted** onions, paired with **lot-level procurement grading** and **Grad-CAM visual explanations**.

## Key SIH-Level Features & Deliverables
1. **Multi-Backbone Transfer Learning Benchmark** (`src/model.py`, `src/train.py`):
   - Benchmarks **MobileNetV2**, **ResNet-18**, and **EfficientNet-B0** (ImageNet-1K pretrained weights cached locally in `models/pretrained/`) on identical splits, comparing Held-Out Accuracy, Macro F1, Edge Inference Latency (ms/image), Parameters, and Model Size (`static/plots/model_benchmark.png`).
2. **Explainable AI (Grad-CAM)** (`src/gradcam.py`):
   - Real-time Grad-CAM attention heatmaps on every uploaded/captured onion image and inside the **Misclassification Gallery** (`static/plots/misclassification_gallery.png`).
3. **Batch Lot Procurement Inspector & CSV Certificate Export** (`app.py`):
   - Multi-image lot upload + 12-onion unseen lot simulator with configurable APMC defect tolerance sliders (`Max Damaged %`, `Max Sprouted %`), **Grade-A / Grade-B / Reject** verdicts, and downloadable CSV Lot Inspection Certificates (`/api/export-lot-csv`).
4. **Human-in-the-Loop Confidence Gate** (`src/evaluate.py`, `static/plots/confidence_calibration.png`):
   - Predictions below `75%` confidence are flagged for manual supervisor review instead of silent auto-grading.
5. **Held-Out Evaluation, ROC-AUC & Confusion Matrix** (`static/plots/confusion_matrix.png`, `static/plots/roc_curves.png`):
   - Evaluated strictly on unseen base onion photographs across red, yellow, and white varieties.
6. **Light-Themed Web Dashboard & Live Camera Capture** (`app.py`, `templates/index.html`):
   - Clean light-background UI supporting file upload, webcam capture, one-click procurement samples, and live CNN backbone switching.

## Quick Start
```bash
cd /Users/simardeepsingh/.gemini/antigravity/scratch/onion-quality-grading

# 1. Train & benchmark all 3 backbones + generate ROC, Grad-CAM, and Confusion Matrix plots
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python run_pipeline.py

# 2. Launch the light-themed web dashboard
.venv/bin/python app.py
# Open http://127.0.0.1:5050 in your browser
```
