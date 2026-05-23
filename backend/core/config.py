"""
backend/core/config.py
───────────────────────
Central settings management using pydantic-settings.
Reads from environment variables and .env file.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Model ────────────────────────────────────────────────────────────
    MODEL_WEIGHTS_PATH: str = "weights/best.pt"
    PRETRAINED_MODEL:   str = "yolov8n.pt"
    CONF_THRESHOLD:     float = 0.25
    IOU_THRESHOLD:      float = 0.45
    IMG_SIZE:           int   = 640
    DEVICE:             str   = "auto"

    # ── API ──────────────────────────────────────────────────────────────
    API_HOST:    str  = "127.0.0.1"
    API_PORT:    int  = 8000
    API_RELOAD:  bool = True

    # ── Dataset ──────────────────────────────────────────────────────────
    DATASET_ROOT:   str = "dataset/processed"
    VINDRCXR_ROOT:  str = "dataset/raw/vindrcxr"

    # ── Output Directories ───────────────────────────────────────────────
    PREDICTIONS_DIR: str = "outputs/predictions"
    HEATMAPS_DIR:    str = "outputs/heatmaps"
    REPORTS_DIR:     str = "outputs/reports"
    LOGS_DIR:        str = "outputs/logs"

    # ── Logging ──────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    # ── Upload ───────────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: List[str] = [".png", ".jpg", ".jpeg", ".dcm", ".dicom"]

    @field_validator("MODEL_WEIGHTS_PATH")
    @classmethod
    def resolve_weights(cls, v: str) -> str:
        p = Path(v)
        if not p.is_absolute():
            return str(PROJECT_ROOT / p)
        return v

    @property
    def weights_path(self) -> Path:
        return Path(self.MODEL_WEIGHTS_PATH)

    @property
    def predictions_path(self) -> Path:
        p = Path(self.PREDICTIONS_DIR)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p

    @property
    def heatmaps_path(self) -> Path:
        p = Path(self.HEATMAPS_DIR)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p

    @property
    def reports_path(self) -> Path:
        p = Path(self.REPORTS_DIR)
        if not p.is_absolute():
            return PROJECT_ROOT / p
        return p


# Singleton settings instance
settings = Settings()
