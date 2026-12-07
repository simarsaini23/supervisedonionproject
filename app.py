"""SIH-level Flask web application for Onion Procurement Quality Grading with Grad-CAM & Batch Lot Inspection."""

import csv
import io
import json
import random
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from PIL import Image

from src.config import (
    BACKBONE_CONFIGS,
    CLASSES,
    CLASS_DISPLAY,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_GALLERY_DIR,
    UPLOADS_DIR,
)
from src.predict import load_trained_model, predict_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB for multi-image lot uploads

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
_MODEL_CACHE: dict[str, tuple] = {}


def _load_json(path: Path, default: dict) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default


def _default_backbone() -> str:
    metrics = _load_json(OUTPUTS_DIR / "evaluation_metrics.json", {})
    champ = metrics.get("champion_backbone", "mobilenet_v2")
    return champ if champ in BACKBONE_CONFIGS else "mobilenet_v2"


def _get_model(backbone_name: str | None = None):
    name = backbone_name if backbone_name in BACKBONE_CONFIGS else _default_backbone()
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = load_trained_model(name)
    return name, _MODEL_CACHE[name]


def _collect_samples() -> list[dict]:
    samples = []
    if not SAMPLE_GALLERY_DIR.exists():
        return samples
    for img_path in sorted(SAMPLE_GALLERY_DIR.glob("*.jpg")):
        parts = img_path.stem.split("_", 2)
        cls = parts[0] if parts[0] in CLASSES else "unknown"
        role = parts[1] if len(parts) > 1 else "sample"
        samples.append({
            "filename": img_path.name,
            "url": f"/static/samples/{img_path.name}",
            "class_key": cls,
            "class_label": CLASS_DISPLAY.get(cls, cls.title()),
            "split_role": "Unseen Held-Out" if role == "heldout" else "Training Reference",
        })
    return samples


def _evaluate_lot_verdict(
    counts: dict[str, int],
    total: int,
    max_damaged_pct: float,
    max_sprouted_pct: float,
) -> dict:
    pcts = {c: round((counts[c] / total) * 100.0, 1) if total else 0.0 for c in CLASSES}
    dmg_pct = pcts["damaged"]
    spr_pct = pcts["sprouted"]

    if dmg_pct <= max_damaged_pct and spr_pct <= max_sprouted_pct:
        verdict = "GRADE-A ACCEPTED"
        verdict_code = "grade-a"
        pricing_note = "100% MSP / Procurement Base Rate — Meets Grade-A storage standard."
    elif dmg_pct <= max_damaged_pct * 1.8 and spr_pct <= max_sprouted_pct * 2.0:
        verdict = "GRADE-B CONDITIONAL"
        verdict_code = "grade-b"
        pricing_note = "Sort & apply quality deduction (8–15% cut); prioritize immediate dispatch."
    else:
        verdict = "LOT REJECTED"
        verdict_code = "rejected"
        pricing_note = "Exceeds APMC/NAFED defect tolerance; high spoilage risk in warehouse storage."

    return {
        "counts": counts,
        "percentages": pcts,
        "verdict": verdict,
        "verdict_code": verdict_code,
        "pricing_note": pricing_note,
    }


@app.route("/")
def index():
    metrics = _load_json(OUTPUTS_DIR / "evaluation_metrics.json", {})
    history = _load_json(OUTPUTS_DIR / "training_history.json", {})
    manifest = _load_json(OUTPUTS_DIR / "dataset_manifest.json", {})
    samples = _collect_samples()
    return render_template(
        "index.html",
        metrics=metrics,
        history=history,
        manifest=manifest,
        samples=samples,
        backbones=BACKBONE_CONFIGS,
        default_backbone=_default_backbone(),
        classes=CLASSES,
        class_display=CLASS_DISPLAY,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Unsupported or corrupted image file."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    saved_name = f"upload_{uuid.uuid4().hex[:10]}{ext}"
    img.save(UPLOADS_DIR / saved_name)

    req_backbone = request.form.get("backbone")
    bb_name, (model, classes, device) = _get_model(req_backbone)
    result = predict_image(img, model, classes, device, backbone_name=bb_name, with_gradcam=True)
    result["image_url"] = f"/static/uploads/{saved_name}"
    result["source_name"] = file.filename
    return jsonify(result)


@app.route("/api/predict-sample", methods=["POST"])
def api_predict_sample():
    payload = request.get_json(silent=True) or {}
    filename = Path(payload.get("filename", "")).name
    sample_path = SAMPLE_GALLERY_DIR / filename
    if not filename or not sample_path.exists():
        return jsonify({"error": "Sample image not found."}), 404

    img = Image.open(sample_path).convert("RGB")
    bb_name, (model, classes, device) = _get_model(payload.get("backbone"))
    result = predict_image(img, model, classes, device, backbone_name=bb_name, with_gradcam=True)
    result["image_url"] = f"/static/samples/{filename}"
    result["source_name"] = filename
    return jsonify(result)


@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    """Grade a multi-onion procurement lot (uploaded files or simulated held-out mandi lot)."""
    if request.content_type and "multipart/form-data" in request.content_type:
        files = request.files.getlist("images")
        bb_req = request.form.get("backbone")
        max_dmg = float(request.form.get("max_damaged_pct", 10.0))
        max_spr = float(request.form.get("max_sprouted_pct", 5.0))
        input_items = []
        for f in files[:24]:
            if not f.filename:
                continue
            try:
                im = Image.open(f.stream).convert("RGB")
                saved = f"lot_{uuid.uuid4().hex[:8]}.jpg"
                im.save(UPLOADS_DIR / saved, quality=90)
                input_items.append((f.filename, im, f"/static/uploads/{saved}"))
            except Exception:
                continue
        if not input_items:
            return jsonify({"error": "No valid images uploaded for lot inspection."}), 400
    else:
        payload = request.get_json(silent=True) or {}
        bb_req = payload.get("backbone")
        max_dmg = float(payload.get("max_damaged_pct", 10.0))
        max_spr = float(payload.get("max_sprouted_pct", 5.0))
        lot_size = min(24, max(3, int(payload.get("lot_size", 12))))

        pool = []
        for cls in CLASSES:
            for p in sorted((PROCESSED_DATA_DIR / "test" / cls).glob("*.jpg")):
                pool.append((cls, p))
        if not pool:
            return jsonify({"error": "Held-out test pool not found."}), 404

        chosen = random.sample(pool, k=min(lot_size, len(pool)))
        input_items = []
        for idx, (cls, p) in enumerate(chosen, start=1):
            im = Image.open(p).convert("RGB")
            saved = f"simlot_{idx:02d}_{uuid.uuid4().hex[:6]}.jpg"
            im.save(UPLOADS_DIR / saved, quality=90)
            input_items.append((p.name, im, f"/static/uploads/{saved}"))

    bb_name, (model, classes, device) = _get_model(bb_req)
    counts = {c: 0 for c in CLASSES}
    items_out = []
    review_count = 0

    for fname, im, url in input_items:
        pred = predict_image(im, model, classes, device, backbone_name=bb_name, with_gradcam=False)
        counts[pred["predicted_class"]] += 1
        if pred["needs_manual_review"]:
            review_count += 1
        items_out.append({
            "filename": fname,
            "image_url": url,
            "predicted_class": pred["predicted_class"],
            "predicted_label": pred["predicted_label"],
            "confidence": pred["confidence"],
            "needs_manual_review": pred["needs_manual_review"],
            "latency_ms": pred["latency_ms"],
        })

    lot_eval = _evaluate_lot_verdict(counts, len(items_out), max_dmg, max_spr)
    lot_report = {
        "lot_id": f"APMC-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:4].upper()}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "backbone": bb_name,
        "backbone_display": BACKBONE_CONFIGS[bb_name]["display"],
        "total_bulbs": len(items_out),
        "manual_review_count": review_count,
        "max_damaged_pct": max_dmg,
        "max_sprouted_pct": max_spr,
        **lot_eval,
        "items": items_out,
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "latest_lot_report.json", "w") as f:
        json.dump(lot_report, f, indent=2)

    return jsonify(lot_report)


@app.route("/api/export-lot-csv")
def api_export_lot_csv():
    lot = _load_json(OUTPUTS_DIR / "latest_lot_report.json", {})
    if not lot or "items" not in lot:
        return jsonify({"error": "Run a Batch Lot Inspection first."}), 404

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Lot ID", lot["lot_id"], "Verdict", lot["verdict"], "Model", lot["backbone_display"]])
    writer.writerow(["Timestamp", lot["timestamp"], "Total Bulbs", lot["total_bulbs"], "Review Flagged", lot["manual_review_count"]])
    writer.writerow([])
    writer.writerow(["#", "Sample Filename", "Predicted Grade", "Confidence (%)", "Manual Review Flag", "Latency (ms)"])
    for idx, item in enumerate(lot["items"], start=1):
        writer.writerow([
            idx,
            item["filename"],
            item["predicted_label"],
            item["confidence"],
            "YES" if item["needs_manual_review"] else "NO",
            item["latency_ms"],
        ])

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={lot['lot_id']}_inspection_report.csv"},
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
