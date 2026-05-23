"""
backend/api/routes/upload.py
──────────────────────────────
POST /api/upload — Accept chest X-ray image uploads.
Supports PNG, JPG, DICOM formats.
"""

from __future__ import annotations

import uuid
import shutil
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from loguru import logger

from backend.core.config import settings
from backend.models.schemas import UploadResponse
from backend.utils.image_utils import (
    load_image, ensure_rgb, encode_image_to_base64, get_image_dimensions
)

router = APIRouter()

# Temp storage for uploaded files (cleared on restart)
UPLOAD_DIR = Path("outputs/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload", response_model=UploadResponse, summary="Upload a chest X-ray image")
async def upload_image(file: UploadFile = File(..., description="Chest X-ray image (PNG/JPG/DICOM)")):
    """
    Upload a chest X-ray image for analysis.

    - Accepts: PNG, JPG, JPEG, DCM, DICOM
    - Returns: file_id (use this for /predict and /heatmap)
    - Preview: base64-encoded thumbnail of the uploaded image
    """
    # ── Validate file type ────────────────────────────────────────────────
    filename   = file.filename or "unknown"
    suffix     = Path(filename).suffix.lower()
    allowed    = [ext.lower() for ext in settings.ALLOWED_EXTENSIONS]

    if suffix not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: '{suffix}'. Allowed: {allowed}",
        )

    # ── Check file size ───────────────────────────────────────────────────
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content   = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max allowed: {settings.MAX_UPLOAD_SIZE_MB} MB",
        )

    # ── Save to temp storage ──────────────────────────────────────────────
    file_id  = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{file_id}{suffix}"
    with open(save_path, "wb") as f_out:
        f_out.write(content)

    logger.info(f"Uploaded: {filename} → {save_path} ({len(content)/1024:.1f} KB)")

    # ── Load and preview ──────────────────────────────────────────────────
    try:
        img = load_image(save_path)
        img_rgb = ensure_rgb(img)
        h, w = img_rgb.shape[:2]

        # Generate thumbnail (max 512px)
        import cv2
        scale = min(512 / max(h, w), 1.0)
        thumb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))
        preview_b64 = encode_image_to_base64(thumb, fmt="PNG")
    except Exception as e:
        logger.error(f"Failed to load image {filename}: {e}")
        raise HTTPException(status_code=422, detail=f"Could not process image: {e}")

    file_type = "dicom" if suffix in (".dcm", ".dicom") else suffix.lstrip(".")

    return UploadResponse(
        file_id     = file_id,
        filename    = filename,
        file_type   = file_type,
        width       = w,
        height      = h,
        preview_b64 = preview_b64,
        message     = "Upload successful. Use file_id to run /predict or /heatmap.",
    )
