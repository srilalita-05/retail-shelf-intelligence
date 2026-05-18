# tests/test_detector.py
#
# PURPOSE:
#   Tests for the detection pipeline.
#   Uses a synthetic image so you don't need real shelf photos to run tests.
#
# USAGE:
#   pytest tests/ -v

import sys
import os
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_image(tmp_path):
    """Create a small synthetic shelf image for testing."""
    import cv2
    img = np.ones((480, 640, 3), dtype=np.uint8) * 200  # grey background
    # Draw coloured rectangles to simulate products
    for i in range(6):
        x1 = 50 + i * 90
        cv2.rectangle(img, (x1, 100), (x1 + 70, 280), (30, 80 + i * 20, 120), -1)
        cv2.rectangle(img, (x1, 300), (x1 + 70, 440), (120, 40 + i * 15, 80), -1)
    img_path = str(tmp_path / "test_shelf.jpg")
    cv2.imwrite(img_path, img)
    return img_path


@pytest.fixture
def mock_detection_result():
    """Build a DetectionResult manually — no model needed."""
    from src.detection.detector import Detection, DetectionResult
    detections = [
        Detection(x1=50,  y1=100, x2=120, y2=280, confidence=0.91, class_id=0, class_name="product"),
        Detection(x1=140, y1=100, x2=210, y2=280, confidence=0.85, class_id=0, class_name="product"),
        Detection(x1=230, y1=100, x2=300, y2=280, confidence=0.78, class_id=0, class_name="product"),
        Detection(x1=50,  y1=300, x2=120, y2=440, confidence=0.72, class_id=0, class_name="product"),
        Detection(x1=140, y1=300, x2=210, y2=440, confidence=0.65, class_id=0, class_name="product"),
        # Simulate a far-away misplaced product
        Detection(x1=580, y1=10,  x2=630, y2=60,  confidence=0.60, class_id=0, class_name="product"),
    ]
    return DetectionResult(
        image_path   = "mock",
        detections   = detections,
        image_width  = 640,
        image_height = 480,
    )


# ── Detection tests ───────────────────────────────────────────────────────────

class TestDetection:

    def test_detection_result_count(self, mock_detection_result):
        assert mock_detection_result.count == 6

    def test_count_by_class(self, mock_detection_result):
        counts = mock_detection_result.count_by_class()
        assert "product" in counts
        assert counts["product"] == 6

    def test_filter_by_confidence(self, mock_detection_result):
        filtered = mock_detection_result.filter_by_confidence(0.80)
        assert filtered.count == 2  # only conf >= 0.80

    def test_detection_properties(self, mock_detection_result):
        d = mock_detection_result.detections[0]
        assert d.width  == pytest.approx(70.0)
        assert d.height == pytest.approx(180.0)
        assert d.area   == pytest.approx(12600.0)
        cx, cy = d.center
        assert cx == pytest.approx(85.0)
        assert cy == pytest.approx(190.0)

    def test_box_property(self, mock_detection_result):
        d = mock_detection_result.detections[0]
        assert d.box == [50, 100, 120, 280]


# ── Counter tests ─────────────────────────────────────────────────────────────

class TestCounter:

    def test_total_count(self, mock_detection_result):
        from src.detection.counter import ProductCounter
        counter = ProductCounter(n_zones=4)
        stats   = counter.count(mock_detection_result)
        assert stats.total_products == 6

    def test_zone_count(self, mock_detection_result):
        from src.detection.counter import ProductCounter
        counter = ProductCounter(n_zones=4)
        stats   = counter.count(mock_detection_result)
        # Total across zones should equal total detections
        zone_total = sum(z.count for z in stats.zones)
        assert zone_total == stats.total_products

    def test_zone_count_equals_n_zones(self, mock_detection_result):
        from src.detection.counter import ProductCounter
        counter = ProductCounter(n_zones=4)
        stats   = counter.count(mock_detection_result)
        assert len(stats.zones) == 4

    def test_avg_confidence(self, mock_detection_result):
        from src.detection.counter import ProductCounter
        counter = ProductCounter()
        stats   = counter.count(mock_detection_result)
        expected_avg = (0.91 + 0.85 + 0.78 + 0.72 + 0.65 + 0.60) / 6
        assert stats.avg_confidence == pytest.approx(expected_avg, rel=1e-4)

    def test_empty_result(self):
        from src.detection.detector import DetectionResult
        from src.detection.counter import ProductCounter
        empty_result = DetectionResult(
            image_path="mock", detections=[], image_width=640, image_height=480
        )
        counter = ProductCounter()
        stats   = counter.count(empty_result)
        assert stats.total_products    == 0
        assert stats.avg_confidence    == 0.0
        assert stats.detection_density == 0.0


# ── Anomaly detection tests ───────────────────────────────────────────────────

class TestAnomalyDetection:

    def _make_stats(self, zone_counts: list, img_w=640, img_h=480):
        """Build a ShelfStats with given per-zone product counts."""
        from src.detection.detector import Detection, DetectionResult
        from src.detection.counter import ProductCounter, ShelfStats, ShelfZone

        # Build synthetic detections spread across zones
        detections = []
        zone_height = img_h / len(zone_counts)
        for zone_idx, count in enumerate(zone_counts):
            cy = zone_idx * zone_height + zone_height / 2
            for i in range(count):
                cx = 50 + i * 80
                detections.append(Detection(
                    x1=cx-30, y1=cy-40, x2=cx+30, y2=cy+40,
                    confidence=0.8, class_id=0, class_name="product"
                ))

        result = DetectionResult(
            image_path="mock", detections=detections,
            image_width=img_w, image_height=img_h
        )
        counter = ProductCounter(n_zones=len(zone_counts))
        return counter.count(result)

    def test_no_anomaly_healthy_shelf(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats    = self._make_stats([10, 12, 9, 11])
        anomalies = detector.detect(stats)
        types = [a.anomaly_type for a in anomalies]
        assert AnomalyType.EMPTY_SHELF not in types
        assert AnomalyType.LOW_STOCK   not in types

    def test_empty_shelf_detected(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector  = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats     = self._make_stats([10, 0, 9, 11])
        anomalies = detector.detect(stats)
        types     = [a.anomaly_type for a in anomalies]
        assert AnomalyType.EMPTY_SHELF in types

    def test_low_stock_detected(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector  = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats     = self._make_stats([10, 3, 9, 11])
        anomalies = detector.detect(stats)
        types     = [a.anomaly_type for a in anomalies]
        assert AnomalyType.LOW_STOCK in types

    def test_anomaly_severity_empty(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector  = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats     = self._make_stats([10, 0, 10, 10])
        anomalies = [a for a in detector.detect(stats) if a.anomaly_type == AnomalyType.EMPTY_SHELF]
        assert all(a.severity == "high" for a in anomalies)

    def test_anomaly_severity_low_stock(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector  = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats     = self._make_stats([10, 4, 10, 10])
        anomalies = [a for a in detector.detect(stats) if a.anomaly_type == AnomalyType.LOW_STOCK]
        assert all(a.severity == "medium" for a in anomalies)

    def test_format_report_no_anomalies(self):
        from src.anomaly.rules import AnomalyDetector
        detector  = AnomalyDetector()
        stats     = self._make_stats([10, 10, 10, 10])
        anomalies = detector.detect(stats)
        report    = detector.format_report(anomalies)
        assert "healthy" in report.lower()

    def test_multiple_empty_zones(self):
        from src.anomaly.rules import AnomalyDetector, AnomalyType
        detector  = AnomalyDetector(empty_shelf_threshold=2, low_stock_threshold=5)
        stats     = self._make_stats([0, 0, 10, 10])
        anomalies = [a for a in detector.detect(stats) if a.anomaly_type == AnomalyType.EMPTY_SHELF]
        assert len(anomalies) == 2


# ── Replay buffer tests ───────────────────────────────────────────────────────

class TestReplayBuffer:

    def test_add_and_sample(self, tmp_path):
        from src.continual_learning.replay_buffer import ReplayBuffer
        import cv2

        buf = ReplayBuffer(max_size=10, buffer_dir=str(tmp_path / "buffer"))

        # Create dummy image + label files
        for i in range(5):
            img_path = str(tmp_path / f"img_{i}.jpg")
            lbl_path = str(tmp_path / f"img_{i}.txt")
            img = np.ones((100, 100, 3), dtype=np.uint8) * (50 + i * 30)
            cv2.imwrite(img_path, img)
            with open(lbl_path, "w") as f:
                f.write(f"0 0.5 0.5 0.3 0.3\n")
            buf.add(img_path, lbl_path, class_names=["product"], phase=1)

        assert buf.size == 5
        samples = buf.sample(3)
        assert len(samples) == 3

    def test_buffer_max_size_respected(self, tmp_path):
        from src.continual_learning.replay_buffer import ReplayBuffer
        import cv2

        buf = ReplayBuffer(max_size=3, buffer_dir=str(tmp_path / "buffer2"))
        for i in range(10):
            img_path = str(tmp_path / f"img2_{i}.jpg")
            lbl_path = str(tmp_path / f"img2_{i}.txt")
            img = np.ones((100, 100, 3), dtype=np.uint8) * 128
            cv2.imwrite(img_path, img)
            open(lbl_path, "w").close()
            buf.add(img_path, lbl_path, phase=1)

        assert buf.size <= 3

    def test_sample_returns_all_when_small(self, tmp_path):
        from src.continual_learning.replay_buffer import ReplayBuffer
        import cv2

        buf = ReplayBuffer(max_size=20, buffer_dir=str(tmp_path / "buffer3"))
        for i in range(4):
            img_path = str(tmp_path / f"img3_{i}.jpg")
            lbl_path = str(tmp_path / f"img3_{i}.txt")
            img = np.ones((100, 100, 3), dtype=np.uint8) * 100
            cv2.imwrite(img_path, img)
            open(lbl_path, "w").close()
            buf.add(img_path, lbl_path, phase=1)

        samples = buf.sample(50)   # request more than buffer has
        assert len(samples) == 4

    def test_stats(self, tmp_path):
        from src.continual_learning.replay_buffer import ReplayBuffer
        import cv2

        buf = ReplayBuffer(max_size=20, buffer_dir=str(tmp_path / "buffer4"))
        for i in range(3):
            img_path = str(tmp_path / f"img4_{i}.jpg")
            lbl_path = str(tmp_path / f"img4_{i}.txt")
            img = np.ones((100, 100, 3), dtype=np.uint8) * 100
            cv2.imwrite(img_path, img)
            open(lbl_path, "w").close()
            buf.add(img_path, lbl_path, class_names=["product"], phase=2)

        stats = buf.stats()
        assert stats["total"] == 3
        assert stats["by_phase"].get(2) == 3


# ── Image utilities tests ─────────────────────────────────────────────────────

class TestImageUtils:

    def test_load_image_cv2(self, synthetic_image):
        from src.utils.image_utils import load_image_cv2
        img = load_image_cv2(synthetic_image)
        assert img is not None
        assert img.shape[2] == 3  # BGR channels

    def test_load_image_missing(self):
        from src.utils.image_utils import load_image_cv2
        with pytest.raises(FileNotFoundError):
            load_image_cv2("/nonexistent/path/image.jpg")

    def test_resize_image(self, synthetic_image):
        from src.utils.image_utils import load_image_cv2, resize_image
        img     = load_image_cv2(synthetic_image)
        resized = resize_image(img, target_size=320)
        assert resized.shape[0] == 320
        assert resized.shape[1] == 320

    def test_draw_bounding_boxes(self, synthetic_image):
        from src.utils.image_utils import load_image_cv2, draw_bounding_boxes
        img       = load_image_cv2(synthetic_image)
        annotated = draw_bounding_boxes(
            img,
            boxes       = [[50, 100, 150, 200]],
            labels      = [0],
            scores      = [0.9],
            class_names = ["product"],
        )
        assert annotated.shape == img.shape
        # Image should have changed (boxes drawn)
        assert not np.array_equal(img, annotated)

    def test_bgr_to_rgb(self, synthetic_image):
        from src.utils.image_utils import load_image_cv2, bgr_to_rgb
        bgr = load_image_cv2(synthetic_image)
        rgb = bgr_to_rgb(bgr)
        # Red and Blue channels should be swapped
        assert not np.array_equal(bgr[:, :, 0], rgb[:, :, 0])
