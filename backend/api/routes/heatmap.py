"""
backend/api/routes/heatmap.py
───────────────────────────────
POST /api/heatmap — Generate Grad-CAM explainability heatmap.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel

from backend.core.dependencies import get_gradcam_service
from backend.models.schemas import HeatmapResponse
from backend.services.gradcam_service import GradCAMService
from backend.utils.image_utils import load_image, ensure_rgb, encode_image_to_base64

router = APIRouter()
UPLOAD_DIR = Path("outputs/uploads")


class HeatmapRequest(BaseModel):
    file_id: str
    method:  str = "EigenCAM"


@router.post("/heatmap", response_model=HeatmapResponse, summary="Generate Grad-CAM heatmap")
async def heatmap(
    request:    HeatmapRequest,
    cam_service: GradCAMService = Depends(get_gradcam_service),
):
    """
    Generate an explainability heatmap for a previously uploaded X-ray.

    Returns two images (base64):
    - `heatmap_b64`: pure colorized heatmap
    - `overlay_b64`: original X-ray with heatmap blended on top
    """
    file_id  = request.file_id
    img_path = _find_upload(file_id)
    if img_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Uploaded file not found for file_id: {file_id}.",
        )

    try:
        img     = load_image(img_path)
        img_rgb = ensure_rgb(img)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not load image: {e}")

    logger.info(f"Generating {request.method} heatmap for file_id={file_id}")

    heatmap_arr = cam_service.generate_heatmap(img_rgb)
    heatmap_colored, overlay = cam_service.overlay_heatmap(img_rgb, heatmap_arr)

    return HeatmapResponse(
        file_id     = file_id,
        method      = request.method,
        heatmap_b64 = encode_image_to_base64(heatmap_colored, fmt="PNG"),
        overlay_b64 = encode_image_to_base64(overlay, fmt="PNG"),
    )


def _find_upload(file_id: str) -> Path | None:
    for path in UPLOAD_DIR.iterdir():
        if path.stem == file_id:
            return path
    return None
