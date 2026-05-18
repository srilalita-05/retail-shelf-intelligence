"""
Product Counter
===============
Counts detected products per class and per shelf zone.

Why a separate file?
  Counting logic can get complex (zone-based counting, deduplication,
  confidence weighting). Keeping it separate makes it easy to improve
  without touching the detector.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from src.detection.detector import DetectionResult


@dataclass
class ZoneCount:
    """Product counts for a rectangular zone of the shelf image."""
    zone_id: str
    zone_box: List[float]      # [x1, y1, x2, y2] in pixels
    counts: Dict[str, int]     # {class_name: count}

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def count_all_products(result: DetectionResult) -> Dict[str, int]:
    """
    Count detections by class across the entire image.

    Returns: {class_name: count}
    """
    return result.count_by_class()


def count_by_zone(
    result: DetectionResult,
    zones: List[Dict],
) -> List[ZoneCount]:
    """
    Count products inside each defined shelf zone.

    A zone is a dict: {"id": str, "box": [x1, y1, x2, y2]}
    A detection is assigned to a zone if its box CENTER falls inside it.

    Args:
        result:  DetectionResult from the detector
        zones:   List of zone dicts

    Returns:
        List of ZoneCount — one per zone
    """
    zone_counts = []

    for zone in zones:
        zone_id  = zone["id"]
        zx1, zy1, zx2, zy2 = zone["box"]
        class_counts: Dict[str, int] = {}

        for det in result.detections:
            # Use center point of detection box
            cx = (det.box[0] + det.box[2]) / 2
            cy = (det.box[1] + det.box[3]) / 2

            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

        zone_counts.append(ZoneCount(
            zone_id=zone_id,
            zone_box=[zx1, zy1, zx2, zy2],
            counts=class_counts,
        ))

    return zone_counts


def build_default_zones(image_width: int, image_height: int, num_zones: int = 3) -> List[Dict]:
    """
    Divide the image into equal vertical strips (left/center/right shelf sections).
    Use this when you don't have manually defined zones.
    """
    zone_width = image_width / num_zones
    zones = []
    for i in range(num_zones):
        x1 = int(i * zone_width)
        x2 = int((i + 1) * zone_width)
        zones.append({
            "id":  f"zone_{i+1}",
            "box": [x1, 0, x2, image_height],
        })
    return zones


def summarize_counts(counts: Dict[str, int]) -> str:
    """Human-readable summary of product counts."""
    if not counts:
        return "No products detected."
    lines = [f"  {name}: {count}" for name, count in sorted(counts.items())]
    total = sum(counts.values())
    lines.append(f"  TOTAL: {total}")
    return "\n".join(lines)
