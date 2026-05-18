# api/main.py
#
# PURPOSE:
#   REST API that wraps the detector, counter, and anomaly detector.
#   The Streamlit dashboard calls these endpoints.
#
# ENDPOINTS:
#   POST /detect              — run detection on an uploaded image
#   GET  /health              — sanity check
#   GET  /buffer/stats        — replay buffer statistics
#   POST /buffer/seed         — seed buffer from processed dataset
#   POST /continual/train     — trigger incremental fine-tuning
#
# USAGE:
#   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
#
# Then open: http://localhost:8000/docs   (auto-generated Swagger UI)

import io
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.detection.detector import ShelfDetector
from src.detection.counter import ProductCounter
from src.anomaly.rules import AnomalyDetector
from src.continual_learning.replay_buffer import ReplayBuffer
from src.continual_learning.trainer import IncrementalTrainer


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title        = cfg.DASHBOARD_TITLE,
    description  = "Retail shelf monitoring API with continual learning",
    version      = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],   # Streamlit runs on a different port
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Lazy-initialise heavy components once ─────────────────────────────────────
# Using a dict so we can replace them after training

_state = {}

def get_detector() -> ShelfDetector:
    if "detector" not in _state:
        _state["detector"] = ShelfDetector()
    return _state["detector"]

def get_counter() -> ProductCounter:
    if "counter" not in _state:
        _state["counter"] = ProductCounter()
    return _state["counter"]

def get_anomaly_detector() -> AnomalyDetector:
    if "anomaly" not in _state:
        _state["anomaly"] = AnomalyDetector()
    return _state["anomaly"]

def get_buffer() -> ReplayBuffer:
    if "buffer" not in _state:
        _state["buffer"] = ReplayBuffer()
    return _state["buffer"]


# ── Response models ───────────────────────────────────────────────────────────

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

class ZoneStats(BaseModel):
    zone_id: int
    count: int

class AnomalyOut(BaseModel):
    type: str
    severity: str
    description: str
    zone_id: int

class DetectionResponse(BaseModel):
    image_width:    int
    image_height:   int
    total_products: int
    counts_by_class: dict
    avg_confidence:  float
    zones:          List[ZoneStats]
    anomalies:      List[AnomalyOut]
    detections:     List[BoundingBox]
    processing_time_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Quick sanity check."""
    return {
        "status":  "ok",
        "model":   cfg.MODEL_NAME,
        "weights": cfg.BEST_WEIGHTS if os.path.exists(cfg.BEST_WEIGHTS) else "pretrained",
        "device":  cfg.DEVICE,
    }


@app.post("/detect", response_model=DetectionResponse)
async def detect(file: UploadFile = File(...)):
    """
    Upload a shelf image, get back detections + anomaly alerts.

    Accepts: JPEG, PNG
    Returns: JSON with bounding boxes, product counts, zone stats, anomalies
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG/PNG)")

    t0 = time.time()

    # Read uploaded bytes into numpy array
    raw = await file.read()
    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    img_array = np.array(pil_img)

    # OpenCV uses BGR
    import cv2
    bgr_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Run detection
    detector = get_detector()
    result   = detector.detect_from_array(bgr_array)
    result.image_path = file.filename  # for display purposes

    # Count products and build zone stats
    counter = get_counter()
    stats   = counter.count(result)

    # Detect anomalies
    anomaly_detector = get_anomaly_detector()
    anomalies        = anomaly_detector.detect(stats)

    elapsed_ms = (time.time() - t0) * 1000

    return DetectionResponse(
        image_width     = stats.image_width,
        image_height    = stats.image_height,
        total_products  = stats.total_products,
        counts_by_class = stats.counts_by_class,
        avg_confidence  = round(stats.avg_confidence, 4),
        zones           = [ZoneStats(zone_id=z.zone_id, count=z.count) for z in stats.zones],
        anomalies       = [
            AnomalyOut(
                type        = a.anomaly_type.value,
                severity    = a.severity,
                description = a.description,
                zone_id     = a.zone_id,
            ) for a in anomalies
        ],
        detections = [
            BoundingBox(
                x1         = d.x1,
                y1         = d.y1,
                x2         = d.x2,
                y2         = d.y2,
                confidence = round(d.confidence, 4),
                class_id   = d.class_id,
                class_name = d.class_name,
            ) for d in result.detections
        ],
        processing_time_ms = round(elapsed_ms, 2),
    )


@app.get("/buffer/stats")
def buffer_stats():
    """Return replay buffer statistics."""
    buf = get_buffer()
    return buf.stats()


@app.post("/buffer/seed")
def seed_buffer(phase: int = 1, max_samples: int = 100):
    """
    Seed the replay buffer from the processed training dataset.
    Call this after initial training.
    """
    trainer = IncrementalTrainer(buffer=get_buffer())
    trainer.seed_buffer_from_phase(phase=phase, max_samples=max_samples)
    return {"status": "ok", "buffer_size": get_buffer().size}


class ContinualTrainRequest(BaseModel):
    new_images_dir: str
    new_labels_dir: str
    class_names:    List[str]
    phase:          int = 2
    epochs:         Optional[int] = None


@app.post("/continual/train")
def continual_train(req: ContinualTrainRequest, background_tasks: BackgroundTasks):
    """
    Trigger incremental fine-tuning in the background.
    Returns immediately — check /health for updated weights.

    Body:
        new_images_dir: path on server to new product images
        new_labels_dir: path on server to new product labels
        class_names:    all class names (old + new)
        phase:          phase number (2, 3, ...)
        epochs:         optional override for number of fine-tuning epochs
    """
    if not os.path.exists(req.new_images_dir):
        raise HTTPException(status_code=400, detail=f"Images dir not found: {req.new_images_dir}")
    if not os.path.exists(req.new_labels_dir):
        raise HTTPException(status_code=400, detail=f"Labels dir not found: {req.new_labels_dir}")

    trainer = IncrementalTrainer(buffer=get_buffer())

    def run_training():
        trainer.train_new_phase(
            new_images_dir = req.new_images_dir,
            new_labels_dir = req.new_labels_dir,
            class_names    = req.class_names,
            phase          = req.phase,
            epochs         = req.epochs,
        )
        # Reload detector with updated weights
        _state["detector"] = ShelfDetector()
        print("[API] Detector reloaded with updated weights.")

    background_tasks.add_task(run_training)

    return {
        "status":  "training_started",
        "phase":   req.phase,
        "message": "Fine-tuning running in background. This takes several minutes on CPU.",
    }
