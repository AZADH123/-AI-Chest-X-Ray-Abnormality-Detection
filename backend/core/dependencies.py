"""
backend/core/dependencies.py
──────────────────────────────
FastAPI dependency injection — provides singleton instances of detector and services.
Model is loaded ONCE at startup and shared across all requests.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from loguru import logger

from backend.core.config import settings
from backend.services.detector import ChestXRayDetector
from backend.services.gradcam_service import GradCAMService
from backend.services.report_service import ReportService


# ─── Singleton Detector ───────────────────────────────────────────────────────

_detector: ChestXRayDetector | None = None


def get_detector() -> ChestXRayDetector:
    """
    FastAPI dependency: returns the singleton ChestXRayDetector.
    Loads the model on first call, reuses on subsequent calls.
    """
    global _detector
    if _detector is None:
        logger.info("Initializing ChestXRayDetector...")
        _detector = ChestXRayDetector(
            weights_path   = settings.weights_path,
            img_size       = settings.IMG_SIZE,
            conf_threshold = settings.CONF_THRESHOLD,
            iou_threshold  = settings.IOU_THRESHOLD,
            device         = settings.DEVICE,
        )
    return _detector


# ─── Singleton GradCAM Service ────────────────────────────────────────────────

_gradcam: GradCAMService | None = None


def get_gradcam_service() -> GradCAMService:
    """Return singleton GradCAMService, reusing the detector's model."""
    global _gradcam
    if _gradcam is None:
        detector = get_detector()
        model    = detector.model  # may be None in demo mode
        _gradcam = GradCAMService(
            model    = model,
            method   = "EigenCAM",
            alpha    = 0.5,
            img_size = settings.IMG_SIZE,
        )
    return _gradcam


# ─── Report Service ───────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_report_service() -> ReportService:
    """Return singleton ReportService."""
    settings.reports_path.mkdir(parents=True, exist_ok=True)
    return ReportService(reports_dir=settings.reports_path)
