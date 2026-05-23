"""
backend/utils/image_utils.py
────────────────────────────
Utility functions for medical image loading, preprocessing, and conversion.
Handles DICOM, PNG, and JPG inputs uniformly.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from loguru import logger
from PIL import Image


# ─── DICOM Support (optional) ────────────────────────────────────────────────
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False
    logger.warning("pydicom not installed. DICOM support disabled.")


# ─── Constants ───────────────────────────────────────────────────────────────
# Standard lung window settings for chest X-ray display
LUNG_WINDOW_CENTER = -600
LUNG_WINDOW_WIDTH  = 1500

# Default image size for model input
DEFAULT_SIZE = 640


# ─── DICOM Utilities ─────────────────────────────────────────────────────────

def load_dicom(dicom_path: Union[str, Path]) -> np.ndarray:
    """
    Load a DICOM file and return an 8-bit grayscale numpy array.

    Applies VOI LUT if available, then rescales to [0, 255].

    Args:
        dicom_path: Path to the .dcm file.

    Returns:
        Grayscale image as np.ndarray with dtype=uint8.

    Raises:
        ImportError: If pydicom is not installed.
        FileNotFoundError: If the file does not exist.
    """
    if not DICOM_AVAILABLE:
        raise ImportError(
            "pydicom is required for DICOM loading. "
            "Install with: pip install pydicom pylibjpeg"
        )

    dicom_path = Path(dicom_path)
    if not dicom_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {dicom_path}")

    ds = pydicom.dcmread(str(dicom_path))

    # Apply VOI LUT (value-of-interest lookup table) if present
    if hasattr(ds, "VOILUTSequence") or hasattr(ds, "WindowCenter"):
        pixel_array = apply_voi_lut(ds.pixel_array, ds)
    else:
        pixel_array = ds.pixel_array.astype(float)

    # Apply photometric interpretation (some DICOM are MONOCHROME1 = inverted)
    if hasattr(ds, "PhotometricInterpretation"):
        if ds.PhotometricInterpretation == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

    # Normalize to [0, 255]
    pixel_min, pixel_max = pixel_array.min(), pixel_array.max()
    if pixel_max > pixel_min:
        pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min) * 255.0
    else:
        pixel_array = np.zeros_like(pixel_array)

    return pixel_array.astype(np.uint8)


def apply_lung_window(
    pixel_array: np.ndarray,
    center: int = LUNG_WINDOW_CENTER,
    width: int = LUNG_WINDOW_WIDTH,
) -> np.ndarray:
    """
    Apply a lung window to a CT/X-ray pixel array.

    Standard lung window (center=-600, width=1500) enhances lung tissue
    and nodule visibility.

    Args:
        pixel_array: Raw HU or raw pixel values.
        center:      Window center (HU).
        width:       Window width (HU).

    Returns:
        uint8 windowed image.
    """
    lower = center - width // 2
    upper = center + width // 2
    clipped = np.clip(pixel_array, lower, upper)
    normalized = (clipped - lower) / (upper - lower) * 255.0
    return normalized.astype(np.uint8)


# ─── General Image Utilities ─────────────────────────────────────────────────

def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    Load an image from disk, handling DICOM and standard formats.

    Returns an 8-bit grayscale or RGB numpy array.
    """
    image_path = Path(image_path)
    suffix = image_path.suffix.lower()

    if suffix in (".dcm", ".dicom"):
        return load_dicom(image_path)
    else:
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        # Convert to uint8 if needed
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return img


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """
    Ensure image is in RGB format (H, W, 3).

    YOLOv8 expects 3-channel RGB images.
    """
    if image.ndim == 2:
        # Grayscale → RGB
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        # RGBA → RGB
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        # Assume BGR (OpenCV default) → RGB
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}")


def resize_image(
    image: np.ndarray,
    size: int = DEFAULT_SIZE,
    keep_aspect: bool = True,
) -> np.ndarray:
    """
    Resize image to a square of `size × size` pixels.

    If keep_aspect=True, pads with black to maintain aspect ratio (letterbox).
    """
    h, w = image.shape[:2]

    if keep_aspect:
        scale = size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to square
        pad_h = size - new_h
        pad_w = size - new_w
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        left, right = pad_w // 2, pad_w - pad_w // 2

        if image.ndim == 3:
            resized = cv2.copyMakeBorder(
                resized, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
        else:
            resized = cv2.copyMakeBorder(
                resized, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=0
            )
        return resized
    else:
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to float32 in [0.0, 1.0].
    """
    return image.astype(np.float32) / 255.0


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Dramatically improves visibility of subtle lung nodules and opacities
    in chest X-rays without over-amplifying noise.

    Args:
        image:      Grayscale uint8 image.
        clip_limit: Threshold for contrast limiting.
        tile_size:  Grid size for histogram equalization.

    Returns:
        CLAHE-enhanced uint8 image.
    """
    if image.ndim == 3:
        # Convert to LAB, apply to L channel, convert back
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        lab[:, :, 0] = clahe.apply(l_channel)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(image)


# ─── Encoding Utilities ──────────────────────────────────────────────────────

def encode_image_to_base64(image: np.ndarray, fmt: str = "PNG") -> str:
    """
    Encode a numpy image array to a base64 string for API transport.

    Args:
        image: RGB or grayscale numpy array (uint8).
        fmt:   Output format: 'PNG' or 'JPEG'.

    Returns:
        Base64-encoded string (without data URI prefix).
    """
    if image.ndim == 3 and image.shape[2] == 3:
        pil_img = Image.fromarray(image, mode="RGB")
    else:
        if image.ndim == 3:
            image = image[:, :, 0]
        pil_img = Image.fromarray(image, mode="L")

    buffer = io.BytesIO()
    pil_img.save(buffer, format=fmt)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def decode_base64_to_image(b64_string: str) -> np.ndarray:
    """
    Decode a base64 string back to a numpy image array.
    """
    image_bytes = base64.b64decode(b64_string)
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def numpy_to_pil(image: np.ndarray) -> Image.Image:
    """Convert a numpy RGB uint8 array to a PIL Image."""
    if image.ndim == 2:
        return Image.fromarray(image, mode="L")
    return Image.fromarray(image.astype(np.uint8), mode="RGB")


def pil_to_numpy(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a numpy uint8 array (RGB)."""
    img = pil_img.convert("RGB")
    return np.array(img, dtype=np.uint8)


def save_image(image: np.ndarray, path: Union[str, Path], fmt: str = "PNG") -> None:
    """
    Save a numpy image to disk.

    Args:
        image: RGB uint8 array.
        path:  Output path.
        fmt:   Format string ('PNG', 'JPEG').
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pil_img = numpy_to_pil(image)
    pil_img.save(str(path), format=fmt)
    logger.debug(f"Saved image → {path}")


def get_image_dimensions(image_path: Union[str, Path]) -> Tuple[int, int]:
    """Return (width, height) of an image without fully loading it."""
    image_path = Path(image_path)
    if image_path.suffix.lower() in (".dcm", ".dicom"):
        if DICOM_AVAILABLE:
            ds = pydicom.dcmread(str(image_path), stop_before_pixels=True)
            return ds.Columns, ds.Rows
    with Image.open(str(image_path)) as img:
        return img.size  # (width, height)
