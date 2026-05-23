"""
backend/api/routes/predict.py
───────────────────────────────
POST /api/predict — Run YOLOv8 detection on an uploaded image.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel

from backend.core.dependencies import get_detector, get_report_service
from backend.models.schemas import DetectionResponse
from backend.services.detector import ChestXRayDetector
from backend.services.report_service import ReportService
from backend.utils.image_utils import load_image, ensure_rgb, encode_image_to_base64

router = APIRouter()

UPLOAD_DIR = Path("outputs/uploads")


class PredictRequest(BaseModel):
    file_id:  str
    filename: str = "image"


@router.post("/predict", response_model=DetectionResponse, summary="Run abnormality detection")
async def predict(
    request:        PredictRequest,
    detector:       ChestXRayDetector = Depends(get_detector),
    report_service: ReportService     = Depends(get_report_service),
):
    """
    Run YOLOv8 abnormality detection on a previously uploaded X-ray.

    - Returns annotated image (base64) with bounding boxes
    - Returns list of detected findings with confidence scores
    - Automatically saves a JSON report
    """
    # ── Locate uploaded file ──────────────────────────────────────────────
    file_id = request.file_id
    img_path = _find_upload(file_id)
    if img_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Uploaded file not found for file_id: {file_id}. Please upload first.",
        )

    # ── Load image ────────────────────────────────────────────────────────
    try:
        img     = load_image(img_path)
        img_rgb = ensure_rgb(img)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not load image: {e}")

    # ── Run detection ─────────────────────────────────────────────────────
    logger.info(f"Running detection on file_id={file_id}")
    result = detector.predict(img_rgb)

    # ── Encode annotated image ────────────────────────────────────────────
    annotated_b64 = encode_image_to_base64(result.annotated_img, fmt="PNG")

    # ── Save report ───────────────────────────────────────────────────────
    report_service.create_report(
        file_id      = file_id,
        filename     = request.filename,
        detections   = result.detections,
        inference_ms = result.inference_ms,
        demo_mode    = result.demo_mode,
    )

    return DetectionResponse(
        file_id        = file_id,
        filename       = request.filename,
        detections     = result.detections,
        num_detections = len(result.detections),
        annotated_b64  = annotated_b64,
        model_version  = detector.model_version,
        inference_ms   = result.inference_ms,
        demo_mode      = result.demo_mode,
    )


def _find_upload(file_id: str) -> Path | None:
    """Search for an uploaded file matching the file_id (any extension)."""
    for path in UPLOAD_DIR.iterdir():
        if path.stem == file_id:
            return path
    return None
