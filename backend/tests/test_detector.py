"""
backend/tests/test_detector.py
────────────────────────────────
Unit tests for ChestXRayDetector in demo mode (no weights needed).
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.models.schemas import BoundingBox, DetectionItem, DetectionResult
from backend.services.detector import ChestXRayDetector, _get_severity


@pytest.fixture
def demo_detector(tmp_path):
    """Detector in demo mode (no weights file)."""
    return ChestXRayDetector(
        weights_path="nonexistent_weights.pt",
        img_size=640,
        conf_threshold=0.25,
    )


@pytest.fixture
def sample_image():
    return np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)


class TestSeverityMapping:
    def test_high_severity(self):
        assert _get_severity(0.80) == "high"

    def test_medium_severity(self):
        assert _get_severity(0.60) == "medium"

    def test_low_severity(self):
        assert _get_severity(0.30) == "low"

    def test_boundary_high(self):
        assert _get_severity(0.75) == "high"

    def test_boundary_medium(self):
        assert _get_severity(0.50) == "medium"


class TestDemoDetector:
    def test_demo_mode_enabled(self, demo_detector):
        assert demo_detector.demo_mode is True
        assert demo_detector.is_loaded() is False

    def test_demo_predict_returns_result(self, demo_detector, sample_image):
        result = demo_detector.predict(sample_image)
        assert isinstance(result, DetectionResult)

    def test_demo_predict_has_detections(self, demo_detector, sample_image):
        result = demo_detector.predict(sample_image)
        assert len(result.detections) > 0

    def test_demo_predict_annotated_image(self, demo_detector, sample_image):
        result = demo_detector.predict(sample_image)
        assert result.annotated_img is not None
        assert result.annotated_img.shape[:2] == sample_image.shape[:2]

    def test_demo_mode_flag(self, demo_detector, sample_image):
        result = demo_detector.predict(sample_image)
        assert result.demo_mode is True

    def test_detection_items_have_valid_fields(self, demo_detector, sample_image):
        result = demo_detector.predict(sample_image)
        for det in result.detections:
            assert isinstance(det, DetectionItem)
            assert 0.0 <= det.confidence <= 1.0
            assert det.class_name
            assert det.severity in ("high", "medium", "low", "unknown")
            assert det.bbox.x1 < det.bbox.x2
            assert det.bbox.y1 < det.bbox.y2


class TestDrawBoxes:
    def test_draw_boxes_output_same_size(self, demo_detector, sample_image):
        from backend.utils.image_utils import ensure_rgb
        img_rgb = ensure_rgb(sample_image)
        result = demo_detector.predict(img_rgb)
        annotated = demo_detector.draw_boxes(img_rgb, result.detections)
        assert annotated.shape == img_rgb.shape

    def test_draw_boxes_empty_detections(self, demo_detector, sample_image):
        from backend.utils.image_utils import ensure_rgb
        img_rgb = ensure_rgb(sample_image)
        annotated = demo_detector.draw_boxes(img_rgb, [])
        assert annotated.shape == img_rgb.shape
