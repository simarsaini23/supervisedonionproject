const imageInput = document.getElementById("image-input");
const dropZone = document.getElementById("drop-zone");
const backboneSelect = document.getElementById("backbone-select");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultCard = document.getElementById("result-card");
const resultImage = document.getElementById("result-image");
const resultGradcam = document.getElementById("result-gradcam");
const resultBadge = document.getElementById("result-badge");
const resultConfidence = document.getElementById("result-confidence");
const resultLatency = document.getElementById("result-latency");
const resultReviewFlag = document.getElementById("result-review-flag");
const resultAction = document.getElementById("result-action");
const probList = document.getElementById("prob-list");
const resultSource = document.getElementById("result-source");

// Camera elements
const modeTabs = document.querySelectorAll(".mode-tab");
const uploadPane = document.getElementById("mode-upload-pane");
const cameraPane = document.getElementById("mode-camera-pane");
const cameraVideo = document.getElementById("camera-video");
const cameraCanvas = document.getElementById("camera-canvas");
const startCameraBtn = document.getElementById("start-camera-btn");
const snapCameraBtn = document.getElementById("snap-camera-btn");
const cameraStatus = document.getElementById("camera-status");
let activeStream = null;

// Batch Lot elements
const maxDamagedSlider = document.getElementById("max-damaged-slider");
const maxSproutedSlider = document.getElementById("max-sprouted-slider");
const maxDamagedVal = document.getElementById("max-damaged-val");
const maxSproutedVal = document.getElementById("max-sprouted-val");
const simulateLotBtn = document.getElementById("simulate-lot-btn");
const batchFileInput = document.getElementById("batch-file-input");
const exportCsvBtn = document.getElementById("export-csv-btn");
const lotResults = document.getElementById("lot-results");
const lotSummaryBanner = document.getElementById("lot-summary-banner");
const lotIdTag = document.getElementById("lot-id-tag");
const lotVerdictTitle = document.getElementById("lot-verdict-title");
const lotPricingNote = document.getElementById("lot-pricing-note");
const lotStatsChips = document.getElementById("lot-stats-chips");
const lotItemsGrid = document.getElementById("lot-items-grid");

const CLASS_ORDER = ["acceptable", "damaged", "sprouted"];
const CLASS_LABELS = {
  acceptable: "Acceptable",
  damaged: "Damaged",
  sprouted: "Sprouted",
};

function renderPrediction(data) {
  resultPlaceholder.classList.add("hidden");
  resultCard.classList.remove("hidden");

  resultImage.src = data.image_url;
  resultGradcam.src = data.gradcam_url || data.image_url;
  resultBadge.textContent = data.predicted_label;
  resultBadge.className = `grade-badge grade-${data.predicted_class}`;
  resultConfidence.textContent = `${data.confidence.toFixed(1)}% confidence`;
  resultLatency.textContent = `${data.latency_ms.toFixed(1)} ms`;

  if (data.needs_manual_review) {
    resultReviewFlag.classList.remove("hidden");
  } else {
    resultReviewFlag.classList.add("hidden");
  }

  resultAction.textContent = data.action;
  resultSource.textContent = `Model: ${data.backbone_display} · Inspected file: ${data.source_name}`;

  probList.innerHTML = "";
  for (const cls of CLASS_ORDER) {
    const pct = data.probabilities?.[cls] ?? 0;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-row-head">
        <span>${CLASS_LABELS[cls]}</span>
        <span>${pct.toFixed(1)}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill fill-${cls}" style="width: ${pct}%"></div>
      </div>
    `;
    probList.appendChild(row);
  }
}

async function uploadFile(file) {
  const form = new FormData();
  form.append("image", file);
  form.append("backbone", backboneSelect.value);
  const res = await fetch("/api/predict", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Prediction failed.");
    return;
  }
  renderPrediction(data);
}

async function predictSample(filename) {
  const res = await fetch("/api/predict-sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, backbone: backboneSelect.value }),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Sample prediction failed.");
    return;
  }
  renderPrediction(data);
}

imageInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    uploadFile(e.target.files[0]);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-active");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-active");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-active");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    uploadFile(e.dataTransfer.files[0]);
  }
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    predictSample(btn.dataset.filename);
  });
});

// Upload vs Live Camera tabs
modeTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    modeTabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    if (tab.dataset.mode === "camera") {
      uploadPane.classList.add("hidden");
      cameraPane.classList.remove("hidden");
    } else {
      cameraPane.classList.add("hidden");
      uploadPane.classList.remove("hidden");
    }
  });
});

startCameraBtn.addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    cameraStatus.textContent = "Camera API not supported in this browser context.";
    return;
  }
  try {
    activeStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    cameraVideo.srcObject = activeStream;
    snapCameraBtn.disabled = false;
    cameraStatus.textContent = "Camera live. Position onion on light surface and click Capture & Grade Onion.";
  } catch (err) {
    cameraStatus.textContent = `Camera permission denied or unavailable (${err.message}). Use file upload instead.`;
  }
});

snapCameraBtn.addEventListener("click", () => {
  if (!activeStream) return;
  cameraCanvas.width = cameraVideo.videoWidth || 480;
  cameraCanvas.height = cameraVideo.videoHeight || 360;
  const ctx = cameraCanvas.getContext("2d");
  ctx.drawImage(cameraVideo, 0, 0, cameraCanvas.width, cameraCanvas.height);
  cameraCanvas.toBlob((blob) => {
    if (blob) {
      const file = new File([blob], "webcam_capture.jpg", { type: "image/jpeg" });
      uploadFile(file);
    }
  }, "image/jpeg", 0.92);
});

// Batch Lot Inspection
maxDamagedSlider.addEventListener("input", () => {
  maxDamagedVal.textContent = `${maxDamagedSlider.value}%`;
});
maxSproutedSlider.addEventListener("input", () => {
  maxSproutedVal.textContent = `${maxSproutedSlider.value}%`;
});

function renderLotReport(lot) {
  lotResults.classList.remove("hidden");
  exportCsvBtn.classList.remove("hidden");

  lotSummaryBanner.className = `lot-summary-banner verdict-${lot.verdict_code}`;
  lotIdTag.textContent = `${lot.lot_id} · ${lot.backbone_display} · ${lot.timestamp}`;
  lotVerdictTitle.textContent = lot.verdict;
  lotPricingNote.textContent = lot.pricing_note;

  lotStatsChips.innerHTML = `
    <div class="stat-chip">Acceptable: ${lot.counts.acceptable}/${lot.total_bulbs} (${lot.percentages.acceptable}%)</div>
    <div class="stat-chip">Damaged: ${lot.counts.damaged}/${lot.total_bulbs} (${lot.percentages.damaged}%)</div>
    <div class="stat-chip">Sprouted: ${lot.counts.sprouted}/${lot.total_bulbs} (${lot.percentages.sprouted}%)</div>
    <div class="stat-chip">Manual Review: ${lot.manual_review_count}</div>
  `;

  lotItemsGrid.innerHTML = "";
  for (const item of lot.items) {
    const card = document.createElement("div");
    card.className = "lot-item-card";
    card.innerHTML = `
      <img src="${item.image_url}" alt="${item.predicted_label}" />
      <div class="lot-item-meta">
        <span class="pill pill-${item.predicted_class}">${item.predicted_label} (${item.confidence}%)</span>
        <span>${item.needs_manual_review ? "⚠️ Review Gate" : "✓ Auto-Graded"}</span>
      </div>
    `;
    lotItemsGrid.appendChild(card);
  }
}

simulateLotBtn.addEventListener("click", async () => {
  simulateLotBtn.disabled = true;
  simulateLotBtn.textContent = "Inspecting Lot...";
  try {
    const res = await fetch("/api/predict-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "simulate",
        lot_size: 12,
        backbone: backboneSelect.value,
        max_damaged_pct: Number(maxDamagedSlider.value),
        max_sprouted_pct: Number(maxSproutedSlider.value),
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Batch simulation failed.");
      return;
    }
    renderLotReport(data);
  } finally {
    simulateLotBtn.disabled = false;
    simulateLotBtn.textContent = "Simulate 12-Onion Procurement Lot";
  }
});

batchFileInput.addEventListener("change", async (e) => {
  if (!e.target.files || e.target.files.length === 0) return;
  const form = new FormData();
  for (const file of e.target.files) {
    form.append("images", file);
  }
  form.append("backbone", backboneSelect.value);
  form.append("max_damaged_pct", maxDamagedSlider.value);
  form.append("max_sprouted_pct", maxSproutedSlider.value);

  const res = await fetch("/api/predict-batch", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Batch upload failed.");
    return;
  }
  renderLotReport(data);
});
