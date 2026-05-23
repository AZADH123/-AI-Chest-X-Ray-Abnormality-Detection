"""
backend/api/routes/health.py
──────────────────────────────
GET /api/health — System health check endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.core.config import settings
from backend.core.dependencies import get_detector
from backend.models.schemas import HealthResponse
from backend.services.detector import ChestXRayDetector

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health_check(detector: ChestXRayDetector = Depends(get_detector)):
    """
    Returns current system status:
    - Model load state
    - GPU availability
    - Demo mode status
    - API version
    """
    gpu_available = False
    gpu_name      = None

    try:
        import torch
        if torch.cuda.is_available():
            gpu_available = True
            gpu_name      = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return HealthResponse(
        status        = "ok",
        model_loaded  = detector.is_loaded(),
        demo_mode     = detector.demo_mode,
        gpu_available = gpu_available,
        gpu_name      = gpu_name,
        model_path    = str(settings.weights_path),
        version       = "1.0.0",
    )
