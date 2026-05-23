"""
backend/tests/test_schemas.py
───────────────────────────────
Unit tests for Pydantic API schemas.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.models.schemas import (
    BoundingBox, DetectionItem, DetectionResponse,
    UploadResponse, HeatmapResponse, HealthResponse,
)


class TestBoundingBox:
    def test_basic_creation(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.width == 90
        assert bbox.height == 180
        assert bbox.area == 90 * 180

    def test_center(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        assert bbox.center == (50.0, 50.0)


class TestDetectionItem:
    def test_auto_severity_high(self):
        item = DetectionItem(
            class_id=15, class_name="Nodule/Mass", confidence=0.85,
            bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
        )
        assert item.severity == "high"

    def test_auto_severity_medium(self):
        item = DetectionItem(
            class_id=5, class_name="Consolidation", confidence=0.60,
            bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
        )
        assert item.severity == "medium"

    def test_auto_severity_low(self):
        item = DetectionItem(
            class_id=1, class_name="Atelectasis", confidence=0.30,
            bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
        )
        assert item.severity == "low"

    def test_manual_severity_override(self):
        item = DetectionItem(
            class_id=1, class_name="Atelectasis", confidence=0.90,
            severity="low",  # manually override
            bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
        )
        assert item.severity == "low"

    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            DetectionItem(
                class_id=0, class_name="Test", confidence=1.5,
                bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
            )


class TestDetectionResponse:
    def _make_detections(self):
        return [
            DetectionItem(
                class_id=15, class_name="Nodule/Mass", confidence=0.80,
                bbox=BoundingBox(x1=10, y1=10, x2=100, y2=100),
            ),
        ]

    def test_num_detections_auto(self):
        resp = DetectionResponse(
            file_id="abc", filename="test.png",
            detections=self._make_detections(),
            num_detections=0,  # should be overridden
            annotated_b64="dGVzdA==",
        )
        assert resp.num_detections == 1

    def test_summary_generated_with_detections(self):
        resp = DetectionResponse(
            file_id="abc", filename="test.png",
            detections=self._make_detections(),
            num_detections=1,
            annotated_b64="dGVzdA==",
        )
        assert len(resp.summary) > 0
        assert "Nodule" in resp.summary or "abnormalit" in resp.summary

    def test_summary_no_detections(self):
        resp = DetectionResponse(
            file_id="abc", filename="test.png",
            detections=[],
            num_detections=0,
            annotated_b64="dGVzdA==",
        )
        assert "normal" in resp.summary.lower() or "no abnormalities" in resp.summary.lower()


class TestHealthResponse:
    def test_defaults(self):
        resp = HealthResponse(
            model_loaded=False, demo_mode=True,
            gpu_available=False, gpu_name=None,
            model_path="weights/best.pt",
        )
        assert resp.status == "ok"
        assert resp.version == "1.0.0"
