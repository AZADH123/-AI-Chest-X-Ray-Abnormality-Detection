"""
backend/main.py
────────────────
FastAPI application factory for the AI Chest X-Ray Abnormality Detection System.

Start the server:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from backend.api.routes import health, heatmap, predict, report, upload
from backend.core.config import settings
from backend.core.dependencies import get_detector, get_gradcam_service


# ─── Logging Setup ────────────────────────────────────────────────────────────

def setup_logging():
    log_dir = PROJECT_ROOT / settings.LOGS_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        sys.stderr,
        level  = settings.LOG_LEVEL,
        format = "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — {message}",
        colorize = True,
    )
    logger.add(
        log_dir / settings.LOG_LEVEL.lower() / "xray_{time}.log"
        if False else log_dir / "xray_system.log",
        level     = settings.LOG_LEVEL,
        rotation  = "10 MB",
        retention = "7 days",
        compression = "zip",
    )


# ─── Lifespan (startup/shutdown) ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks before the app starts accepting requests."""
    setup_logging()
    logger.info("=" * 60)
    logger.info("  AI Chest X-Ray Abnormality Detection System")
    logger.info("  Version: 1.0.0")
    logger.info("=" * 60)

    # Pre-load model at startup
    logger.info("Loading detection model...")
    detector = get_detector()
    if detector.demo_mode:
        logger.warning("⚠  Running in DEMO MODE — no trained weights found.")
        logger.warning("   To train: python backend/training/train.py")
    else:
        logger.info(f"✅ Model loaded: {settings.weights_path}")

    # Pre-init GradCAM
    get_gradcam_service()

    # Ensure output directories exist
    for d in ["outputs/uploads", "outputs/predictions", "outputs/heatmaps", "outputs/reports", "outputs/logs"]:
        (PROJECT_ROOT / d).mkdir(parents=True, exist_ok=True)

    logger.info(f"🚀 API ready at http://{settings.API_HOST}:{settings.API_PORT}")
    logger.info(f"📚 Swagger UI: http://{settings.API_HOST}:{settings.API_PORT}/docs")

    yield  # ← Application runs here

    logger.info("Shutting down AI Chest X-Ray System...")


# ─── Application Factory ──────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title       = "AI Chest X-Ray Abnormality Detection System",
        description = (
            "A fully local AI-assisted screening system for detecting radiological "
            "abnormalities in chest X-rays using YOLOv8.\n\n"
            "⚕ **Medical Disclaimer**: This system is an AI-assisted screening tool for "
            "educational and research purposes only. It is NOT a substitute for "
            "professional radiological diagnosis."
        ),
        version     = "1.0.0",
        docs_url    = "/docs",
        redoc_url   = "/redoc",
        lifespan    = lifespan,
    )

    # ── CORS ────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins     = ["*"],   # In production: restrict to your frontend URL
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    # ── Routes ──────────────────────────────────────────────────────────
    api_prefix = "/api"
    app.include_router(health.router,  prefix=api_prefix, tags=["System"])
    app.include_router(upload.router,  prefix=api_prefix, tags=["Upload"])
    app.include_router(predict.router, prefix=api_prefix, tags=["Detection"])
    app.include_router(heatmap.router, prefix=api_prefix, tags=["Explainability"])
    app.include_router(report.router,  prefix=api_prefix, tags=["Reports"])

    # ── Root redirect ────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse({
            "message": "AI Chest X-Ray Detection API",
            "docs":    f"http://{settings.API_HOST}:{settings.API_PORT}/docs",
            "health":  f"http://{settings.API_HOST}:{settings.API_PORT}/api/health",
        })

    # ── Global exception handler ─────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code = 500,
            content     = {"detail": f"Internal server error: {str(exc)}"},
        )

    return app


app = create_app()
