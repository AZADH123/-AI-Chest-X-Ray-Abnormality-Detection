"""
backend/models/schemas.py
──────────────────────────
Pydantic models for all FastAPI request/response types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Bounding Box ────────────────────────────────────────────────────────────

class BoundingBox(BaseModel):
    """Absolute pixel bounding box."""
    x1: float = Field(..., description="Left x-coordinate (pixels)")
    y1: float = Field(..., description="Top y-coordinate (pixels)")
    x2: float = Field(..., description="Right x-coordinate (pixels)")
    y2: float = Field(..., description="Bottom y-coordinate (pixels)")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


# ─── Detection Item ──────────────────────────────────────────────────────────

class DetectionItem(BaseModel):
    """A single detected abnormality."""
    class_id:   int   = Field(..., description="Class index")
    class_name: str   = Field(..., description="Human-readable class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence [0, 1]")
    bbox:       BoundingBox
    severity:   str   = Field("unknown", description="Inferred severity: low | medium | high")

    @model_validator(mode="after")
    def infer_severity(self) -> "DetectionItem":
        """Auto-assign severity from confidence when not explicitly set."""
        if self.severity == "unknown":
            if self.confidence >= 0.75:
                self.severity = "high"
            elif self.confidence >= 0.50:
                self.severity = "medium"
            else:
                self.severity = "low"
        return self


# ─── Upload ──────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    file_id:       str  = Field(..., description="Unique ID for this uploaded file")
    filename:      str
    file_type:     str  = Field(..., description="'dicom' | 'png' | 'jpg'")
    width:         int
    height:        int
    preview_b64:   str  = Field(..., description="Base64-encoded preview PNG")
    message:       str  = "Upload successful"


# ─── Detection ───────────────────────────────────────────────────────────────

class DetectionResponse(BaseModel):
    file_id:       str
    filename:      str
    timestamp:     str  = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    detections:    List[DetectionItem]
    num_detections: int
    annotated_b64: str  = Field(..., description="Base64-encoded annotated image PNG")
    model_version: str  = "yolov8n"
    inference_ms:  float = Field(0.0, description="Inference time in milliseconds")
    demo_mode:     bool  = Field(False, description="True if using demo/mock detections")
    summary:       str   = ""

    def model_post_init(self, __context: Any) -> None:
        self.num_detections = len(self.detections)
        if not self.summary:
            if self.num_detections == 0:
                self.summary = "No abnormalities detected. Results appear normal."
            else:
                classes = list({d.class_name for d in self.detections})
                self.summary = (
                    f"Detected {self.num_detections} abnormalit{'y' if self.num_detections == 1 else 'ies'}: "
                    f"{', '.join(classes)}. "
                    "This is an AI-assisted screening result — please consult a radiologist."
                )


# ─── Heatmap ─────────────────────────────────────────────────────────────────

class HeatmapResponse(BaseModel):
    file_id:       str
    method:        str  = Field("EigenCAM", description="CAM method used")
    heatmap_b64:   str  = Field(..., description="Base64-encoded heatmap overlay PNG")
    overlay_b64:   str  = Field(..., description="Base64-encoded original+heatmap overlay PNG")
    timestamp:     str  = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ─── Report ──────────────────────────────────────────────────────────────────

class DetectionReport(BaseModel):
    file_id:       str
    filename:      str
    timestamp:     str
    patient_note:  str = "AI-assisted screening — not a clinical diagnosis"
    detections:    List[DetectionItem]
    num_detections: int
    summary:       str
    metrics:       dict = Field(default_factory=dict)


# ─── Health ──────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:        str  = "ok"
    model_loaded:  bool
    demo_mode:     bool
    gpu_available: bool
    gpu_name:      Optional[str]
    model_path:    str
    version:       str  = "1.0.0"
    timestamp:     str  = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ─── Internal dataclass (not Pydantic) ───────────────────────────────────────

@dataclass
class DetectionResult:
    """
    Internal result object from ChestXRayDetector.predict().
    Converted to DetectionResponse before returning via API.
    """
    detections:    list = field(default_factory=list)   # list of DetectionItem
    annotated_img: Any  = None                           # np.ndarray
    inference_ms:  float = 0.0
    demo_mode:     bool  = False
