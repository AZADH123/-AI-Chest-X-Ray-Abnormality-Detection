"""
backend/services/detector.py
──────────────────────────────
Core YOLOv8 detection service for chest X-ray abnormality detection.

Provides:
  - ChestXRayDetector: main OOP interface for model loading and inference
  - Demo mode: returns mock detections when no model weights are available
  - Bounding box drawing with color-coded severity labels
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from backend.models.schemas import BoundingBox, DetectionItem, DetectionResult
from backend.utils.image_utils import ensure_rgb, resize_image, normalize_image

# ─── Class definitions ────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
    "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung cavity", "Lung cyst", "Mediastinal shift", "Nodule/Mass",
    "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
    "Rib fracture", "Other lesion", "No finding",
]

# Color per severity (BGR for OpenCV)
SEVERITY_COLORS = {
    "high":    (0,   50,  255),  # Red
    "medium":  (0,  165,  255),  # Orange
    "low":     (0,  255,  165),  # Cyan-green
    "unknown": (200, 200, 200),  # Gray
}


def _get_severity(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    elif confidence >= 0.50:
        return "medium"
    return "low"


class ChestXRayDetector:
    """
    YOLOv8-based chest X-ray abnormality detector.

    Falls back to 'demo mode' with mock detections when weights are unavailable,
    so the full UI pipeline can be tested without a trained model.
    """

    def __init__(
        self,
        weights_path: str | Path = "weights/best.pt",
        img_size: int            = 640,
        conf_threshold: float    = 0.25,
        iou_threshold: float     = 0.45,
        device: str              = "auto",
    ):
        self.weights_path  = Path(weights_path)
        self.img_size      = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold  = iou_threshold
        self.device        = device
        self.model         = None
        self.demo_mode     = False
        self.model_version = "yolov8n"

        self._load_model()

    # ─── Model Loading ───────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Attempt to load YOLO weights; fall back to demo mode on failure."""
        if not self.weights_path.exists():
            logger.warning(
                f"Model weights not found at: {self.weights_path}\n"
                "  → Running in DEMO MODE with mock detections.\n"
                "  → Train the model with: python backend/training/train.py"
            )
            self.demo_mode = True
            return

        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights_path))
            # Warm up the model
            dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False, conf=self.conf_threshold)
            self.model_version = self.weights_path.stem
            logger.info(f"✅ Model loaded: {self.weights_path}")
            self.demo_mode = False
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            logger.warning("Falling back to DEMO MODE.")
            self.model = None
            self.demo_mode = True

    def is_loaded(self) -> bool:
        return self.model is not None

    # ─── Preprocessing ───────────────────────────────────────────────────

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Prepare an image for inference.
        Converts to RGB, applies letterbox resize.
        """
        img = ensure_rgb(image)
        # YOLOv8 handles its own preprocessing internally,
        # but we ensure correct channel order here.
        return img

    # ─── Inference ───────────────────────────────────────────────────────

    def predict(self, image: np.ndarray) -> DetectionResult:
        """
        Run detection on a preprocessed image.

        Args:
            image: RGB uint8 numpy array (any size).

        Returns:
            DetectionResult with detections list and annotated image.
        """
        if self.demo_mode:
            return self._demo_predict(image)

        img_rgb = self.preprocess(image)
        h, w = img_rgb.shape[:2]

        t0 = time.perf_counter()
        results = self.model.predict(
            img_rgb,
            imgsz     = self.img_size,
            conf      = self.conf_threshold,
            iou       = self.iou_threshold,
            device    = self.device,
            verbose   = False,
            max_det   = 50,
        )
        inference_ms = (time.perf_counter() - t0) * 1000

        detections = []
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            boxes  = result.boxes.xyxy.cpu().numpy()    # [N, 4] absolute pixels
            confs  = result.boxes.conf.cpu().numpy()    # [N]
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)  # [N]

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                conf    = float(confs[i])
                cls_id  = int(cls_ids[i])
                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "Unknown"
                severity = _get_severity(conf)

                detections.append(DetectionItem(
                    class_id   = cls_id,
                    class_name = cls_name,
                    confidence = conf,
                    severity   = severity,
                    bbox       = BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                ))

        annotated = self.draw_boxes(img_rgb.copy(), detections)
        logger.info(f"Detected {len(detections)} abnormalities in {inference_ms:.1f}ms")

        return DetectionResult(
            detections    = detections,
            annotated_img = annotated,
            inference_ms  = inference_ms,
            demo_mode     = False,
        )

    def _demo_predict(self, image: np.ndarray) -> DetectionResult:
        """
        Return mock detections for UI demonstration without real weights.
        Simulates realistic chest X-ray findings.
        """
        logger.info("DEMO MODE: generating mock detections")
        img_rgb = ensure_rgb(image)
        h, w = img_rgb.shape[:2]

        # Mock detections placed in realistic anatomical locations
        mock_detections = [
            DetectionItem(
                class_id=15, class_name="Nodule/Mass", confidence=0.82, severity="high",
                bbox=BoundingBox(x1=w*0.55, y1=h*0.25, x2=w*0.68, y2=h*0.38),
            ),
            DetectionItem(
                class_id=17, class_name="Pleural thickening", confidence=0.61, severity="medium",
                bbox=BoundingBox(x1=w*0.08, y1=h*0.30, x2=w*0.22, y2=h*0.70),
            ),
            DetectionItem(
                class_id=5, class_name="Consolidation", confidence=0.44, severity="low",
                bbox=BoundingBox(x1=w*0.35, y1=h*0.55, x2=w*0.60, y2=h*0.72),
            ),
        ]

        annotated = self.draw_boxes(img_rgb.copy(), mock_detections)
        return DetectionResult(
            detections    = mock_detections,
            annotated_img = annotated,
            inference_ms  = 12.5,
            demo_mode     = True,
        )

    # ─── Visualization ───────────────────────────────────────────────────

    def draw_boxes(
        self,
        image: np.ndarray,
        detections: list[DetectionItem],
        line_thickness: int = 2,
        font_scale: float   = 0.55,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on an RGB image.

        Args:
            image:      RGB uint8 array (will be modified in-place copy).
            detections: List of DetectionItem.
            line_thickness: Box border width.
            font_scale: Label font size.

        Returns:
            Annotated RGB image.
        """
        img = image.copy()
        # Convert to BGR for OpenCV drawing, then back to RGB
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        for det in detections:
            x1 = int(det.bbox.x1)
            y1 = int(det.bbox.y1)
            x2 = int(det.bbox.x2)
            y2 = int(det.bbox.y2)
            color   = SEVERITY_COLORS.get(det.severity, SEVERITY_COLORS["unknown"])
            label   = f"{det.class_name} {det.confidence:.0%}"

            # Draw filled rectangle for label background
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            label_y = max(y1 - 4, th + 4)
            cv2.rectangle(img_bgr, (x1, label_y - th - baseline - 2), (x1 + tw + 4, label_y + 2), color, -1)

            # Draw bounding box
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, line_thickness)

            # Draw label text (white on colored background)
            cv2.putText(img_bgr, label, (x1 + 2, label_y - baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Add disclaimer watermark
        disclaimer = "AI-Assisted Screening | Not a clinical diagnosis"
        cv2.putText(img_bgr, disclaimer, (10, img_bgr.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
