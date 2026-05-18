# config.py — central configuration for the entire project
# Change paths here if your folder layout differs

import os

# ── Root paths ──────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR          = os.path.join(ROOT_DIR, "data")
RAW_DIR           = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR     = os.path.join(DATA_DIR, "processed")
REPLAY_BUFFER_DIR = os.path.join(DATA_DIR, "replay_buffer")

MODELS_DIR      = os.path.join(ROOT_DIR, "models")
CHECKPOINTS_DIR = os.path.join(MODELS_DIR, "checkpoints")
CONFIGS_DIR     = os.path.join(MODELS_DIR, "configs")

# ── Dataset ──────────────────────────────────────────────────────────────────
# After you download SKU-110K, point RAW_DIR at the folder containing
# the images/ and annotations/ subdirectories.
DATASET_YAML = os.path.join(CONFIGS_DIR, "sku110k.yaml")

# How many images to use for quick experiments (set None to use all)
SUBSET_SIZE = 500

# Train / val split ratio
TRAIN_RATIO = 0.85

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME    = "yolov8n.pt"   # nano — fastest on CPU
BEST_WEIGHTS  = os.path.join(CHECKPOINTS_DIR, "best.pt")

# ── Training ─────────────────────────────────────────────────────────────────
EPOCHS      = 30          # enough for a prototype; increase for better accuracy
BATCH_SIZE  = 8           # safe for 8 GB RAM; lower to 4 if you get OOM errors
IMG_SIZE    = 640
DEVICE      = "cpu"
WORKERS     = 2

# ── Inference ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD        = 0.45

# ── Anomaly detection thresholds ─────────────────────────────────────────────
EMPTY_SHELF_MAX_PRODUCTS    = 2    # fewer than this → "empty shelf" alert
LOW_STOCK_MAX_PRODUCTS      = 5    # fewer than this → "low stock" alert
MISPLACED_IOU_THRESHOLD     = 0.1  # overlap below this → possible misplacement

# ── Continual learning ────────────────────────────────────────────────────────
REPLAY_BUFFER_MAX_SIZE = 200   # max images kept in replay buffer
REPLAY_SAMPLE_SIZE     = 50    # how many old samples to mix in per new training round
CL_EPOCHS              = 10    # fine-tuning epochs per incremental update

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_TITLE = "Retail Shelf Intelligence"
