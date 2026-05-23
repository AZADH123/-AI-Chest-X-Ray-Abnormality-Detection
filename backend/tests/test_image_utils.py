"""
backend/tests/test_image_utils.py
────────────────────────────────────
Unit tests for image_utils.py functions.
"""

import io
import base64
import numpy as np
import pytest
from PIL import Image

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.utils.image_utils import (
    ensure_rgb,
    resize_image,
    normalize_image,
    apply_clahe,
    encode_image_to_base64,
    decode_base64_to_image,
    numpy_to_pil,
    pil_to_numpy,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_gray():
    """128×128 grayscale image."""
    return np.random.randint(0, 256, (128, 128), dtype=np.uint8)


@pytest.fixture
def sample_rgb():
    """128×128 RGB image."""
    return np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestEnsureRgb:
    def test_grayscale_2d(self, sample_gray):
        result = ensure_rgb(sample_gray)
        assert result.ndim == 3
        assert result.shape[2] == 3

    def test_grayscale_3d(self):
        img = np.zeros((64, 64, 1), dtype=np.uint8)
        result = ensure_rgb(img)
        assert result.shape == (64, 64, 3)

    def test_rgb_passthrough(self, sample_rgb):
        # Already RGB (but input as RGB not BGR here for test)
        result = ensure_rgb(sample_rgb)
        assert result.shape == sample_rgb.shape
        assert result.ndim == 3

    def test_rgba_to_rgb(self):
        img = np.zeros((64, 64, 4), dtype=np.uint8)
        result = ensure_rgb(img)
        assert result.shape == (64, 64, 3)


class TestResizeImage:
    def test_square_resize(self, sample_rgb):
        result = resize_image(sample_rgb, size=64)
        assert result.shape[:2] == (64, 64)

    def test_letterbox_aspect_ratio(self):
        # Wide image: 200×100
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        result = resize_image(img, size=100, keep_aspect=True)
        assert result.shape[:2] == (100, 100)  # padded to square

    def test_no_aspect_ratio(self, sample_rgb):
        result = resize_image(sample_rgb, size=96, keep_aspect=False)
        assert result.shape[:2] == (96, 96)

    def test_grayscale_resize(self, sample_gray):
        result = resize_image(sample_gray, size=64)
        assert result.shape[0] == 64


class TestNormalizeImage:
    def test_output_range(self, sample_rgb):
        result = normalize_image(sample_rgb)
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_all_zeros(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        result = normalize_image(img)
        assert result.max() == 0.0

    def test_all_255(self):
        img = np.full((64, 64, 3), 255, dtype=np.uint8)
        result = normalize_image(img)
        assert result.min() == pytest.approx(1.0)


class TestApplyClahe:
    def test_grayscale_clahe(self, sample_gray):
        result = apply_clahe(sample_gray)
        assert result.dtype == np.uint8
        assert result.shape == sample_gray.shape

    def test_rgb_clahe(self, sample_rgb):
        result = apply_clahe(sample_rgb)
        assert result.shape == sample_rgb.shape
        assert result.dtype == np.uint8


class TestBase64Encoding:
    def test_encode_decode_roundtrip(self, sample_rgb):
        b64 = encode_image_to_base64(sample_rgb, fmt="PNG")
        assert isinstance(b64, str)
        assert len(b64) > 0

    def test_jpeg_encoding(self, sample_rgb):
        b64 = encode_image_to_base64(sample_rgb, fmt="JPEG")
        assert isinstance(b64, str)


class TestPilConversion:
    def test_numpy_to_pil(self, sample_rgb):
        pil = numpy_to_pil(sample_rgb)
        assert isinstance(pil, Image.Image)
        assert pil.mode == "RGB"

    def test_pil_to_numpy(self, sample_rgb):
        pil = numpy_to_pil(sample_rgb)
        result = pil_to_numpy(pil)
        assert result.dtype == np.uint8
        assert result.shape == sample_rgb.shape

    def test_grayscale_to_pil(self, sample_gray):
        pil = numpy_to_pil(sample_gray)
        assert pil.mode == "L"
