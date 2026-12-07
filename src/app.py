"""FastAPI web server for vidhai — Plant Leaf Disease Detection System."""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotator import analyze_leaf_image, load_onnx_bundle

ONNX_PATH = PROJECT_ROOT / "models" / "vidhai_features.onnx"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "vidhai_classifier.npz"
METRICS_PATH = PROJECT_ROOT / "models" / "training_metrics.json"
STATIC_DIR = PROJECT_ROOT / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

STATE: dict = {
    "bundle": None,
    "metrics": None,
}


def ensure_model_loaded() -> None:
    """Load ONNX model bundle and metrics once into STATE (idempotent)."""
    if STATE["bundle"] is None and ONNX_PATH.exists() and CLASSIFIER_PATH.exists():
        STATE["bundle"] = load_onnx_bundle(ONNX_PATH, CLASSIFIER_PATH)
    if STATE["metrics"] is None and METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            STATE["metrics"] = json.load(f)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_model_loaded()
    yield


app = FastAPI(title="vidhai — Plant Disease Detection", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    """Serve the vidhai web application."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> JSONResponse:
    """Report service and trained model readiness."""
    ensure_model_loaded()
    bundle = STATE["bundle"]
    metrics = STATE.get("metrics") or {}
    return JSONResponse({
        "status": "ok",
        "brand": "vidhai",
        "model_loaded": bundle is not None,
        "num_classes": len(bundle.class_names) if bundle is not None else 0,
        "test_accuracy": metrics.get("test_accuracy"),
        "architecture": metrics.get("architecture", "MobileNetV3-Large"),
    })


@app.get("/api/samples")
async def list_samples() -> JSONResponse:
    """Return built-in sample leaf images for quick testing."""
    samples_dir = STATIC_DIR / "samples"
    items = []
    if samples_dir.exists():
        for p in sorted(samples_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                label = p.stem.replace("_", " ").title()
                items.append({
                    "name": label,
                    "filename": p.name,
                    "url": f"/static/samples/{p.name}",
                })
    return JSONResponse({"samples": items})


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> JSONResponse:
    """Scan an uploaded leaf image, annotate diseased regions, and return preventive measures."""
    ensure_model_loaded()
    if STATE["bundle"] is None:
        raise HTTPException(
            status_code=503,
            detail="Trained model artifacts not found. Run scripts/train_model.py and scripts/export_onnx.py first.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file (JPG, PNG, WebP).")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds 15 MB limit.")

    try:
        result = analyze_leaf_image(
            image_bytes=raw_bytes,
            bundle=STATE["bundle"],
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=False)
