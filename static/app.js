const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropzoneEmpty = document.getElementById("dropzone-empty");
const previewWrapper = document.getElementById("preview-wrapper");
const previewImg = document.getElementById("preview-img");
const fileNameEl = document.getElementById("file-name");
const changeBtn = document.getElementById("change-btn");
const scanBtn = document.getElementById("scan-btn");
const scanBeam = document.getElementById("scan-beam");
const errorBox = document.getElementById("error-box");

const modelBadge = document.getElementById("model-badge");
const samplesBar = document.getElementById("samples-bar");
const samplesList = document.getElementById("samples-list");

const resultsSection = document.getElementById("results-section");
const resultImage = document.getElementById("result-image");
const downloadBtn = document.getElementById("download-btn");
const regionSummary = document.getElementById("region-summary");
const tabButtons = document.querySelectorAll(".tab-btn");

const healthBadge = document.getElementById("health-badge");
const confidencePill = document.getElementById("confidence-pill");
const diseaseTitle = document.getElementById("disease-title");
const cropSubtitle = document.getElementById("crop-subtitle");
const pathogenType = document.getElementById("pathogen-type");
const pathogenName = document.getElementById("pathogen-name");
const severityLevel = document.getElementById("severity-level");
const affectedArea = document.getElementById("affected-area");
const diseaseSummary = document.getElementById("disease-summary");
const preventiveList = document.getElementById("preventive-list");
const symptomsList = document.getElementById("symptoms-list");
const treatmentList = document.getElementById("treatment-list");
const topPredictions = document.getElementById("top-predictions");

let selectedFile = null;
let currentImages = null;
let activeView = "annotated";

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function setSelectedFile(file) {
  clearError();
  selectedFile = file;
  fileNameEl.textContent = file.name;
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.src = ev.target.result;
    dropzoneEmpty.classList.add("hidden");
    previewWrapper.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

function renderList(el, items) {
  el.innerHTML = "";
  items.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    el.appendChild(li);
  });
}

function setImageView(view) {
  activeView = view;
  tabButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  if (currentImages && currentImages[view]) {
    resultImage.src = currentImages[view];
  }
}

function renderResults(data) {
  const pred = data.prediction;
  currentImages = data.images;
  setImageView("annotated");
  downloadBtn.href = data.images.annotated;

  if (pred.is_healthy) {
    regionSummary.textContent = "No disease lesions detected.";
    healthBadge.textContent = "Healthy Leaf";
    healthBadge.className = "health-badge healthy";
  } else {
    const count = data.regions.length;
    regionSummary.textContent = `Annotated ${count} affected region${count === 1 ? "" : "s"} (~${pred.affected_area_pct}% leaf focus).`;
    healthBadge.textContent = "Disease Detected";
    healthBadge.className = "health-badge diseased";
  }

  confidencePill.textContent = `Confidence: ${(pred.confidence * 100).toFixed(1)}%`;
  diseaseTitle.textContent = pred.disease_name;
  cropSubtitle.textContent = `Crop: ${pred.crop}`;
  pathogenType.textContent = pred.pathogen_type;
  pathogenName.textContent = pred.pathogen;
  severityLevel.textContent = pred.severity;
  affectedArea.textContent = pred.is_healthy ? "0%" : `${pred.affected_area_pct}%`;
  diseaseSummary.textContent = pred.summary;

  renderList(preventiveList, pred.preventive_measures);
  renderList(symptomsList, pred.symptoms);
  renderList(treatmentList, pred.treatment);

  topPredictions.innerHTML = "";
  data.top_predictions.forEach((item) => {
    const pct = (item.confidence * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "pred-row";
    row.innerHTML = `
      <div class="pred-row-head">
        <span>${item.crop} — <strong>${item.disease_name}</strong></span>
        <span>${pct}%</span>
      </div>
      <div class="pred-bar-bg">
        <div class="pred-bar-fill" style="width: ${Math.max(2, Number(pct))}%"></div>
      </div>
    `;
    topPredictions.appendChild(row);
  });

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function scanSelectedFile() {
  if (!selectedFile) {
    showError("Please choose a leaf image first.");
    return;
  }
  clearError();
  scanBtn.disabled = true;
  changeBtn.disabled = true;
  scanBtn.textContent = "Scanning...";
  scanBeam.classList.remove("hidden");

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);
    const resp = await fetch("/api/analyze", { method: "POST", body: formData });
    const payload = await resp.json();
    if (!resp.ok) {
      throw new Error(payload.detail || "Scan failed.");
    }
    renderResults(payload);
  } catch (err) {
    showError(err.message || "Failed to analyze leaf image.");
  } finally {
    scanBeam.classList.add("hidden");
    scanBtn.disabled = false;
    changeBtn.disabled = false;
    scanBtn.textContent = "Scan Leaf";
  }
}

async function initStatusAndSamples() {
  try {
    const healthResp = await fetch("/api/health");
    const health = await healthResp.json();
    if (health.model_loaded) {
      const acc = health.test_accuracy ? ` • ${(health.test_accuracy * 100).toFixed(1)}% Test Acc` : "";
      modelBadge.textContent = `${health.num_classes} Classes Ready${acc}`;
    } else {
      modelBadge.textContent = "Model Not Loaded";
    }
  } catch {
    modelBadge.textContent = "Offline";
  }

  try {
    const sResp = await fetch("/api/samples");
    const sData = await sResp.json();
    if (sData.samples && sData.samples.length > 0) {
      samplesBar.classList.remove("hidden");
      sData.samples.forEach((sample) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-chip";
        btn.textContent = sample.name;
        btn.addEventListener("click", async () => {
          const imgResp = await fetch(sample.url);
          const blob = await imgResp.blob();
          const sampleFile = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
          setSelectedFile(sampleFile);
          await scanSelectedFile();
        });
        samplesList.appendChild(btn);
      });
    }
  } catch {
    // Samples are optional
  }
}

dropzone.addEventListener("click", (e) => {
  if (e.target.closest(".preview-actions")) return;
  if (previewWrapper.classList.contains("hidden")) {
    fileInput.click();
  }
});

dropzone.addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === " ") && previewWrapper.classList.contains("hidden")) {
    e.preventDefault();
    fileInput.click();
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) setSelectedFile(file);
});

changeBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

scanBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  scanSelectedFile();
});

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => setImageView(btn.dataset.view));
});

initStatusAndSamples();
