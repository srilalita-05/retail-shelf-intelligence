# dashboard/app.py
#
# PURPOSE:
#   Streamlit dashboard for retail shelf monitoring.
#   Calls the FastAPI backend for inference and anomaly detection.
#   Can also run standalone (without the API) by importing modules directly.
#
# USAGE:
#   # Option 1: With API backend (start API first)
#   uvicorn api.main:app --port 8000
#   streamlit run dashboard/app.py
#
#   # Option 2: Standalone (no API needed)
#   streamlit run dashboard/app.py -- --standalone

import io
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import requests
from PIL import Image


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = cfg.DASHBOARD_TITLE,
    page_icon  = "🛒",
    layout     = "wide",
)

API_URL = f"http://localhost:{cfg.API_PORT}"


# ── Helpers ───────────────────────────────────────────────────────────────────

def api_available() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def call_api_detect(image_bytes: bytes) -> dict:
    """Send image to /detect endpoint and return JSON response."""
    r = requests.post(
        f"{API_URL}/detect",
        files={"file": ("image.jpg", image_bytes, "image/jpeg")},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def detect_standalone(image: Image.Image) -> dict:
    """Run detection directly without the API (imports modules locally)."""
    import cv2
    from src.detection.detector import ShelfDetector
    from src.detection.counter import ProductCounter
    from src.anomaly.rules import AnomalyDetector

    img_array = np.array(image)
    bgr_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    detector = ShelfDetector()
    result   = detector.detect_from_array(bgr_array)

    counter  = ProductCounter()
    stats    = counter.count(result)

    anomaly_detector = AnomalyDetector()
    anomalies        = anomaly_detector.detect(stats)

    return {
        "image_width":      stats.image_width,
        "image_height":     stats.image_height,
        "total_products":   stats.total_products,
        "counts_by_class":  stats.counts_by_class,
        "avg_confidence":   round(stats.avg_confidence, 4),
        "zones":            [{"zone_id": z.zone_id, "count": z.count} for z in stats.zones],
        "anomalies":        [a.to_dict() for a in anomalies],
        "detections":       [
            {
                "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                "confidence": d.confidence,
                "class_id": d.class_id,
                "class_name": d.class_name,
            }
            for d in result.detections
        ],
        "processing_time_ms": 0,
    }


def draw_detections_on_image(pil_image: Image.Image, detections: list) -> Image.Image:
    """Draw bounding boxes directly on a PIL image (no OpenCV needed in dashboard)."""
    from PIL import ImageDraw, ImageFont

    img = pil_image.copy()
    draw = ImageDraw.Draw(img)

    colors = {
        "product":   (0, 200, 100),
        "default":   (255, 128, 0),
    }

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cls  = det["class_name"]
        conf = det["confidence"]
        color = colors.get(cls, colors["default"])

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{cls} {conf:.2f}"
        draw.rectangle([x1, y1 - 16, x1 + len(label) * 7, y1], fill=color)
        draw.text((x1 + 2, y1 - 14), label, fill=(255, 255, 255))

    return img


def severity_badge(severity: str) -> str:
    colors = {"high": "🔴", "medium": "🟠", "low": "🟡"}
    return colors.get(severity, "⚪")


# ── Layout ────────────────────────────────────────────────────────────────────

def render_header():
    st.title("🛒 Retail Shelf Intelligence")
    st.markdown("Upload a shelf image to detect products, count stock, and identify anomalies.")
    st.divider()


def render_sidebar(use_api: bool):
    with st.sidebar:
        st.header("Settings")

        st.subheader("Connection")
        if use_api:
            status = api_available()
            st.success("API connected ✅") if status else st.error("API offline ❌")
            if not status:
                st.info("Start the API:\n```\nuvicorn api.main:app --port 8000\n```")
        else:
            st.info("Running standalone (no API)")

        st.divider()
        st.subheader("Detection settings")
        conf = st.slider("Confidence threshold", 0.1, 0.9, cfg.CONFIDENCE_THRESHOLD, 0.05)
        zones = st.slider("Shelf zones", 1, 8, 4)

        st.divider()
        st.subheader("Anomaly thresholds")
        empty_thresh = st.slider("Empty shelf (max products)", 0, 10, cfg.EMPTY_SHELF_MAX_PRODUCTS)
        low_thresh   = st.slider("Low stock (max products)",   1, 20, cfg.LOW_STOCK_MAX_PRODUCTS)

        return conf, zones, empty_thresh, low_thresh


def render_metrics(data: dict):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total products",  data["total_products"])
    col2.metric("Avg confidence",  f"{data['avg_confidence']:.2f}")
    col3.metric("Anomalies found", len(data["anomalies"]))
    col4.metric("Processing time", f"{data.get('processing_time_ms', 0):.0f} ms")


def render_detection_image(pil_image: Image.Image, detections: list):
    annotated = draw_detections_on_image(pil_image, detections)
    st.image(annotated, caption="Detected products", use_column_width=True)


def render_product_chart(counts_by_class: dict):
    if not counts_by_class:
        st.info("No products detected.")
        return

    fig = go.Figure(go.Bar(
        x=list(counts_by_class.keys()),
        y=list(counts_by_class.values()),
        marker_color="#1D9E75",
        text=list(counts_by_class.values()),
        textposition="outside",
    ))
    fig.update_layout(
        title       = "Products by class",
        xaxis_title = "Class",
        yaxis_title = "Count",
        height      = 300,
        margin      = dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_zone_chart(zones: list):
    if not zones:
        return

    zone_ids = [f"Zone {z['zone_id']}" for z in zones]
    counts   = [z["count"] for z in zones]

    # Color zones by stock level
    colors = []
    for c in counts:
        if c <= cfg.EMPTY_SHELF_MAX_PRODUCTS:
            colors.append("#E24B4A")   # red = empty
        elif c <= cfg.LOW_STOCK_MAX_PRODUCTS:
            colors.append("#EF9F27")   # amber = low stock
        else:
            colors.append("#1D9E75")   # green = ok

    fig = go.Figure(go.Bar(
        x=zone_ids, y=counts,
        marker_color=colors,
        text=counts,
        textposition="outside",
    ))
    fig.update_layout(
        title       = "Products by shelf zone",
        xaxis_title = "Zone",
        yaxis_title = "Count",
        height      = 300,
        margin      = dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_anomalies(anomalies: list):
    if not anomalies:
        st.success("✅ No anomalies detected. Shelf looks healthy.")
        return

    st.warning(f"⚠️ {len(anomalies)} anomaly/anomalies detected")
    for a in anomalies:
        badge = severity_badge(a["severity"])
        with st.expander(f"{badge} [{a['type']}] Zone {a['zone_id']}"):
            st.write(a["description"])
            st.write(f"**Severity:** {a['severity'].upper()}")


def render_confidence_histogram(detections: list):
    if not detections:
        return
    confs = [d["confidence"] for d in detections]
    fig = px.histogram(
        x=confs, nbins=20,
        labels={"x": "Confidence", "y": "Count"},
        title="Detection confidence distribution",
        color_discrete_sequence=["#534AB7"],
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_buffer_stats():
    """Show replay buffer stats in sidebar or expander."""
    try:
        r = requests.get(f"{API_URL}/buffer/stats", timeout=3)
        if r.status_code == 200:
            stats = r.json()
            with st.expander("🧠 Replay buffer stats"):
                st.json(stats)
    except Exception:
        pass


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone", action="store_true", help="Run without API")
    # Streamlit passes its own args; ignore unknown ones
    args, _ = parser.parse_known_args()
    use_api = not args.standalone

    render_header()
    conf, n_zones, empty_thresh, low_thresh = render_sidebar(use_api)

    # Update config thresholds from sidebar values
    cfg.CONFIDENCE_THRESHOLD    = conf
    cfg.EMPTY_SHELF_MAX_PRODUCTS = empty_thresh
    cfg.LOW_STOCK_MAX_PRODUCTS   = low_thresh

    # ── File uploader ─────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload a shelf image",
        type=["jpg", "jpeg", "png"],
        help="Upload a retail shelf photo to analyse",
    )

    if uploaded is None:
        st.info("👆 Upload an image to get started.")
        # Show example placeholder
        with st.container():
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown("""
                **What this dashboard shows:**
                - 🔍 Detected products with bounding boxes
                - 📊 Product counts per class and shelf zone
                - 🚨 Anomaly alerts (empty shelves, low stock, misplaced items)
                - 📈 Detection confidence distribution
                """)
        return

    pil_image   = Image.open(uploaded).convert("RGB")
    image_bytes = uploaded.getvalue()

    # ── Run detection ─────────────────────────────────────────────────────────
    with st.spinner("Analysing shelf..."):
        try:
            if use_api and api_available():
                data = call_api_detect(image_bytes)
            else:
                if use_api:
                    st.warning("API not available — running in standalone mode.")
                data = detect_standalone(pil_image)
        except Exception as e:
            st.error(f"Detection failed: {e}")
            return

    # ── Render results ────────────────────────────────────────────────────────
    st.subheader("Summary")
    render_metrics(data)

    st.divider()

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Shelf view")
        render_detection_image(pil_image, data["detections"])

    with right:
        st.subheader("Anomalies")
        render_anomalies(data["anomalies"])

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        render_product_chart(data["counts_by_class"])
    with col2:
        render_zone_chart(data["zones"])

    st.divider()
    render_confidence_histogram(data["detections"])

    if use_api:
        render_buffer_stats()

    # ── Raw JSON (debug) ──────────────────────────────────────────────────────
    with st.expander("Raw response JSON"):
        st.json(data)


if __name__ == "__main__":
    main()
