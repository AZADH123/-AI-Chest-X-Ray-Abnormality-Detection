"""
backend/services/gradcam_service.py
─────────────────────────────────────
Grad-CAM / EigenCAM explainability for YOLOv8.

Uses the pytorch-grad-cam library with EigenCAM (recommended for detection models).
Falls back to a synthetic heatmap if the model or grad-cam library is unavailable.
"""

from __future__ import annotations

import numpy as np
import cv2
from loguru import logger
from pathlib import Path


# ─── Optional imports ────────────────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from pytorch_grad_cam import (
        GradCAM, EigenCAM, GradCAMPlusPlus, LayerCAM,
    )
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False
    logger.warning("pytorch-grad-cam not installed. Using synthetic heatmap fallback.")

SUPPORTED_METHODS = {
    "GradCAM":        "GradCAM",
    "EigenCAM":       "EigenCAM",
    "GradCAMPlusPlus": "GradCAMPlusPlus",
    "LayerCAM":       "LayerCAM",
}


class YOLOv8CAMWrapper(torch.nn.Module if TORCH_AVAILABLE else object):
    """
    Wrapper that makes YOLOv8 compatible with pytorch-grad-cam.
    Extracts the model's backbone output for CAM computation.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # Run through the full model, return raw feature maps
        # We hook into the detection head's first output
        return self.model.model(x)


class GradCAMService:
    """
    Generate activation heatmaps for chest X-ray detections.

    Supports: EigenCAM (default), GradCAM, GradCAM++, LayerCAM.
    Falls back gracefully to synthetic heatmaps when torch/grad-cam unavailable.
    """

    def __init__(
        self,
        model=None,
        method: str   = "EigenCAM",
        alpha: float  = 0.5,
        img_size: int = 640,
    ):
        self.model    = model
        self.method   = method
        self.alpha    = alpha          # overlay transparency
        self.img_size = img_size
        self.cam      = None

        if model is not None and GRADCAM_AVAILABLE and TORCH_AVAILABLE:
            self._setup_cam()

    def _setup_cam(self) -> None:
        """Initialize CAM object with correct target layers."""
        try:
            # Target the last C2f block in YOLOv8 backbone (index -2 of model layers)
            # This gives the richest semantic feature maps for medical imaging
            target_layers = [self.model.model.model[-2]]

            method_map = {
                "GradCAM":         GradCAM,
                "EigenCAM":        EigenCAM,
                "GradCAMPlusPlus": GradCAMPlusPlus,
                "LayerCAM":        LayerCAM,
            }
            cam_cls = method_map.get(self.method, EigenCAM)

            self.cam = cam_cls(
                model         = self.model.model,
                target_layers = target_layers,
            )
            logger.info(f"GradCAM initialized: method={self.method}")
        except Exception as e:
            logger.warning(f"Could not initialize GradCAM: {e}. Using synthetic heatmap.")
            self.cam = None

    def _image_to_tensor(self, image: np.ndarray) -> "torch.Tensor":
        """Convert RGB uint8 np.ndarray → float32 tensor [1, 3, H, W] in [0, 1]."""
        import torch
        img_f = image.astype(np.float32) / 255.0
        img_t = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
        return img_t

    def generate_heatmap(self, image: np.ndarray) -> np.ndarray:
        """
        Generate a CAM heatmap for the given image.

        Args:
            image: RGB uint8 numpy array.

        Returns:
            Heatmap as float32 array in [0, 1] (same spatial size as input).
        """
        if self.cam is None or not GRADCAM_AVAILABLE or not TORCH_AVAILABLE:
            return self._synthetic_heatmap(image)

        try:
            import torch
            # Resize to model input size
            h_orig, w_orig = image.shape[:2]
            resized = cv2.resize(image, (self.img_size, self.img_size))
            tensor  = self._image_to_tensor(resized)

            grayscale_cam = self.cam(input_tensor=tensor, targets=None)  # class-agnostic
            heatmap = grayscale_cam[0]  # [H, W] float32

            # Resize heatmap back to original image size
            heatmap = cv2.resize(heatmap, (w_orig, h_orig))
            return heatmap.astype(np.float32)

        except Exception as e:
            logger.warning(f"GradCAM generation failed: {e}. Using synthetic fallback.")
            return self._synthetic_heatmap(image)

    def _synthetic_heatmap(self, image: np.ndarray) -> np.ndarray:
        """
        Generate a synthetic heatmap for demo/fallback.
        Creates a blurred grayscale response centered on the lung regions.
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Simulate lung region attention: bilateral filter + Sobel edges
        bilateral = cv2.bilateralFilter(gray.astype(np.uint8), 9, 75, 75).astype(np.float32)
        sobelx    = cv2.Sobel(bilateral, cv2.CV_32F, 1, 0, ksize=5)
        sobely    = cv2.Sobel(bilateral, cv2.CV_32F, 0, 1, ksize=5)
        magnitude = np.sqrt(sobelx**2 + sobely**2)

        # Normalize and blur for smooth visualization
        if magnitude.max() > 0:
            magnitude = magnitude / magnitude.max()
        heatmap = cv2.GaussianBlur(magnitude, (51, 51), 0)

        return heatmap.astype(np.float32)

    def colorize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """
        Convert a [0,1] float heatmap to a colormapped BGR uint8 image.
        Uses COLORMAP_JET (blue=cold → red=hot).
        """
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        return colored  # BGR

    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Overlay heatmap on original image.

        Args:
            image:   RGB uint8 original.
            heatmap: float32 [0,1] heatmap.

        Returns:
            (heatmap_rgb, overlay_rgb) both as uint8 RGB arrays.
        """
        h, w = image.shape[:2]

        # Colorize
        colored_bgr = self.colorize_heatmap(heatmap)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        # Resize to match original if needed
        if colored_rgb.shape[:2] != (h, w):
            colored_rgb = cv2.resize(colored_rgb, (w, h))

        # Alpha blend: overlay = alpha * heatmap + (1-alpha) * original
        overlay = cv2.addWeighted(
            image.astype(np.float32),
            1.0 - self.alpha,
            colored_rgb.astype(np.float32),
            self.alpha,
            0,
        ).astype(np.uint8)

        return colored_rgb, overlay
